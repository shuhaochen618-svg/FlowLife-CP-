"""Step 5: Camera-Ready Main 10-Model Benchmark Suite for idea007 (FlowLife-CP V2).

Upgraded V2 Suite (Closing Every Critical & Major Audit Finding on Single RTX 4070, < 2.5 GB VRAM):
  1. Primary Benchmark (Table 2): Label-Blind Exchangeable 5-Fold CV × 5 Independent Splits/Seeds [42, 123, 777, 2024, 3407]
     across ALL 10 Fair Models at K = 50 & K = 100, PLUS zero-retrain Variable-K Scan (K in {30, 50, 80, 100}).
  2. Full Protocol/Replicate-Disjoint Stress Test (Table 3): Complete MATR (77) + Tongji (10) + SNL (18) 5-Fold GroupKFold
     × 5 Independent Replicate-Disjoint Splits/Seeds [42, 123, 777, 2024, 3407] across ALL 10 Fair Models,
     WITH explicit Non-SDU (N=306 genuinely grouped) & Tongji+SNL (N=137) subset breakdowns!
  3. Exact V2 Methodological & Fairness Fixes:
       - Centered within-node target standardization (`std(g - mean(g, axis=0))`, fixing V1's 1.64x variance distortion!).
       - Unified exact Dirichlet pinning (`g(1)=0`, `use_pinning=True`) across ALL dual-axis models (zero baseline handicap!).
       - Fixed v-prediction DDIM_Diffusion_50 (`alpha_bar >= 1e-3`, consistent post-clamp DDIM update, `es_steps=50`).
       - Strictly causal `cal_cp`/`test` gating (`is_eval=True` never inspects `eol_cycle`).
       - Proxy-free Exact Guan-LCP sensitivity check (excluding `t_mask_frac` col 39 and `q_nom_log` col 40).
       - Real-cycle uncertainty diagnostics: naive median-RUL mapped coverage, exact Remark 1 (alpha/2, alpha/2)
         Bonferroni union envelope, AND native fixed-grid real-cycle Sup-CP/LCP for `FlowBatt_PadGrid`.
       - Clean non-duplicate Holm family (m=7 unique comparators), cluster-level paired bootstrap on GroupKFold,
         and corrected 5x5 repeated-CV Nadeau-Bengio t-test (`n_te/n_tr = 0.20/0.48`, df=24).
"""

from __future__ import annotations

import json
import random
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

warnings.filterwarnings("ignore")

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR / "src"))
from hw_guard import GLOBAL_HW_GUARD  # noqa: E402  # MUST be imported BEFORE numpy/torch/lightgbm!

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from flowlife_config import (  # noqa: E402
    CACHE_DIR,
    COHORTS,
    CONFORMAL_ALPHA,
    EOL_THRESH,
    K_EVAL_LIST,
    MIN_RUL_REMAINING,
    MIN_SOH_AT_K,
    N_OUTER_FOLDS,
    RESULTS_DIR,
    SHAPE_M,
)
from flowlife_models import (  # noqa: E402
    BiGRUSeq2Traj,
    COL_SOH,
    ConditionalFlowForecaster,
    DDIMDiffusionForecaster,
    FixedGridFlowBattForecaster,
    PatchTransformerForecaster,
    ResMLPDirect,
    count_parameters,
    decode_fixed_grid_to_dual_axis_np,
    extract_cutoff_features_np,
    extract_targets_at_k_np,
)
from functional_cp import (  # noqa: E402
    crps_ensemble_1d,
    crps_gaussian_1d,
    energy_score_ensemble,
    evaluate_functional_conformal,
    evaluate_native_fixed_grid_conformal,
    evaluate_real_cycle_bonferroni_envelope,
    evaluate_rul_conformal,
    evaluate_rul_mc_raw,
    extract_full_life_knee,
    fit_symmetric_loc_kernel,
    nadeau_bengio_corrected_t_p,
    paired_cluster_bootstrap_p,
    reconstruct_real_cycle_soh_error,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Pure FP32 + TF32 is 1.40x faster than BF16 autocast on compact ~318K tensors and avoids bf16 rounding!
USE_BF16_AMP = False
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

PAPER_SEEDS_5 = [42, 123, 777, 2024, 3407]
GROUP_SEEDS_3 = [42, 2024, 3407]
VAR_K_SCAN_LIST = [30, 50, 80, 100]
TRAIN_K_GRID = list(range(30, 101, 10))
S_GRID = np.linspace(1.0 / SHAPE_M, 1.0, SHAPE_M, dtype=np.float32)
DISP_GRID = (0.70, 0.85, 1.00, 1.20, 1.45, 1.75)
TAU_SHARE = 0.35
NOPROXY_TAB_COLS = [c for c in range(50) if c not in (39, 40)]  # Exclude t_mask_frac (39) & q_nom_log (40)
NB_OVERLAP_RATIO = 0.20 / 0.48  # Exact 4-way split ratio n_te / n_tr = 0.4167


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sanitize_json_obj(obj):
    if isinstance(obj, dict):
        return {k: _sanitize_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json_obj(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return None if (not np.isfinite(v)) else v
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    return obj


def _build_multi_k_dataset(
    cell_indices: np.ndarray,
    X_early: np.ndarray,
    QV_early: np.ndarray,
    SOH_full: np.ndarray,
    eol_cycle: np.ndarray,
    q_init: np.ndarray,
    k_list: Tuple[int, ...] | List[int],
    is_eval: bool = False,
) -> Dict[str, np.ndarray]:
    """Build strictly causal cutoff dataset.

    When `is_eval=True` (`cal_cp` and `test`), NEVER inspects `eol_cycle` for gating—filters ONLY
    on causally observed `soh_k > MIN_SOH_AT_K`!
    """
    rows_c, rows_k = [], []
    for k in k_list:
        for ci in cell_indices:
            soh_k = float(X_early[ci, k - 1, COL_SOH])
            if not (np.isfinite(soh_k) and soh_k > MIN_SOH_AT_K):
                continue
            if (not is_eval) and (float(eol_cycle[ci]) < float(k + MIN_RUL_REMAINING)):
                continue
            rows_c.append(int(ci))
            rows_k.append(int(k))
    c_arr = np.array(rows_c, dtype=np.int64)
    k_arr = np.array(rows_k, dtype=np.int32)
    seq_x, seq_m, tab_x = extract_cutoff_features_np(X_early[c_arr], QV_early[c_arr], k_arr, q_init=q_init[c_arr])
    log_rul, g_true, soh_pad, soh_k = extract_targets_at_k_np(SOH_full[c_arr], eol_cycle[c_arr], k_arr, X_early=X_early[c_arr])
    return {
        "cell_idx": c_arr,
        "K": k_arr,
        "seq_x": seq_x,
        "seq_m": seq_m,
        "tab_x": tab_x,
        "log_rul": log_rul,
        "g_true": g_true,
        "g_int": g_true[:, :-1],
        "soh_pad": soh_pad,
        "soh_k": soh_k,
        "soh_obs_seq": X_early[c_arr, :, COL_SOH],
    }


def _fit_feature_scalers(seq_x: np.ndarray, seq_m: np.ndarray, tab_x: np.ndarray) -> Dict[str, np.ndarray]:
    valid = seq_m > 0.5
    v_vals = seq_x[valid]
    sd_seq_raw = np.std(v_vals, axis=0)
    sd_tab_raw = np.std(tab_x, axis=0)
    sd_seq = np.where(sd_seq_raw < 1e-6, 1.0, np.clip(sd_seq_raw, 1e-4, None)).astype(np.float32)
    sd_tab = np.where(sd_tab_raw < 1e-6, 1.0, np.clip(sd_tab_raw, 1e-4, None)).astype(np.float32)
    return {
        "mu_seq": np.mean(v_vals, axis=0).astype(np.float32),
        "sd_seq": sd_seq,
        "mu_tab": np.mean(tab_x, axis=0).astype(np.float32),
        "sd_tab": sd_tab,
    }


def _apply_scalers(seq_x: np.ndarray, seq_m: np.ndarray, tab_x: np.ndarray, sc: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    sx = ((seq_x - sc["mu_seq"]) / sc["sd_seq"]).astype(np.float32) * seq_m[:, :, None]
    tx = ((tab_x - sc["mu_tab"]) / sc["sd_tab"]).astype(np.float32)
    return np.clip(sx, -15.0, 15.0), np.clip(tx, -15.0, 15.0)


def _fit_target_scaler_global_shape(tr_y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Global scalar shape standardizer using CENTERED within-node RMS std (exact unit average variance == 1.0!)."""
    y_mu = np.mean(tr_y, axis=0).astype(np.float32)
    sd_tau = max(float(np.std(tr_y[:, 0])), 1e-4)
    is_const_end = (tr_y.shape[1] > SHAPE_M) and (float(np.std(tr_y[:, -1])) < 1e-8)
    g_cols = tr_y[:, 1:-1] if is_const_end else tr_y[:, 1:]
    # CRITICAL V2 FIX: subtract per-node mean BEFORE global scalar RMS so mean curve slope doesn't inflate sd_g 1.64x!
    g_centered = g_cols - np.mean(g_cols, axis=0, keepdims=True)
    sd_g = max(float(np.std(g_centered)), 1e-4)
    y_sd = np.full(tr_y.shape[1], sd_g, dtype=np.float32)
    y_sd[0] = sd_tau
    return y_mu, y_sd


def _split_fold_4way(
    fold_id: np.ndarray, cohort_id: np.ndarray, test_fold: int, group_ids: Optional[np.ndarray] = None, rng_salt: int = 0
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cal_fold = (test_fold + 1) % N_OUTER_FOLDS
    te_idx = np.where(fold_id == test_fold)[0]
    cal_idx = np.where(fold_id == cal_fold)[0]
    rem_pool = np.where((fold_id != test_fold) & (fold_id != cal_fold))[0]

    rng = np.random.default_rng(1000 + rng_salt * 31 + test_fold)
    es_list, tr_list = [], []
    for c in np.unique(cohort_id):
        c_rem = rem_pool[cohort_id[rem_pool] == c]
        if group_ids is None:
            perm = rng.permutation(c_rem)
            n_es = max(2, int(round(0.20 * len(perm))))
            es_list.append(perm[:n_es])
            tr_list.append(perm[n_es:])
        else:
            u_g = rng.permutation(np.unique(group_ids[c_rem]))
            n_g_es = max(1, int(round(0.20 * len(u_g))))
            es_set = set(u_g[:n_g_es].tolist())
            es_list.append(np.array([i for i in c_rem if group_ids[i] in es_set], dtype=np.int64))
            tr_list.append(np.array([i for i in c_rem if group_ids[i] not in es_set], dtype=np.int64))
    es_idx = np.sort(np.concatenate(es_list))
    tr_idx = np.sort(np.concatenate(tr_list))
    assert set(tr_idx).isdisjoint(es_idx) and set(tr_idx).isdisjoint(cal_idx) and set(es_idx).isdisjoint(cal_idx)
    assert set(te_idx).isdisjoint(tr_idx) and set(te_idx).isdisjoint(es_idx) and set(te_idx).isdisjoint(cal_idx)
    return tr_idx, es_idx, cal_idx, te_idx


class FairLGBMDirectModel:
    def __init__(self, seed: int, use_pinning: bool = True) -> None:
        self.seed = seed
        self.use_pinning = bool(use_pinning)
        self.s_nodes = S_GRID[:-1] if self.use_pinning else S_GRID
        self.m_pred = len(self.s_nodes)

    def _expand_shape_X(self, tab_x: np.ndarray) -> np.ndarray:
        N = len(tab_x)
        return np.concatenate([np.repeat(tab_x, self.m_pred, axis=0), np.tile(self.s_nodes, N)[:, None]], axis=-1).astype(np.float32)

    def fit(self, tr_tab: np.ndarray, tr_lrul: np.ndarray, tr_g: np.ndarray, es_tab: np.ndarray, es_lrul: np.ndarray, es_g: np.ndarray) -> "FairLGBMDirectModel":
        kw = dict(n_estimators=800, learning_rate=0.04, num_leaves=31, min_child_samples=20, subsample=0.85, subsample_freq=1, colsample_bytree=0.85, n_jobs=6, verbose=-1)
        self.rul_med = lgb.LGBMRegressor(objective="regression", random_state=self.seed, **kw).fit(
            tr_tab, tr_lrul, eval_set=[(es_tab, es_lrul)], callbacks=[lgb.early_stopping(35, verbose=False)]
        )
        self.rul_lo = lgb.LGBMRegressor(objective="quantile", alpha=0.10, random_state=self.seed + 1, **kw).fit(
            tr_tab, tr_lrul, eval_set=[(es_tab, es_lrul)], callbacks=[lgb.early_stopping(35, verbose=False)]
        )
        self.rul_hi = lgb.LGBMRegressor(objective="quantile", alpha=0.90, random_state=self.seed + 2, **kw).fit(
            tr_tab, tr_lrul, eval_set=[(es_tab, es_lrul)], callbacks=[lgb.early_stopping(35, verbose=False)]
        )
        g_tr_use = tr_g[:, :-1] if self.use_pinning else tr_g
        g_es_use = es_g[:, :-1] if self.use_pinning else es_g
        X_tr_s, y_tr_s = self._expand_shape_X(tr_tab), g_tr_use.reshape(-1)
        X_es_s, y_es_s = self._expand_shape_X(es_tab), g_es_use.reshape(-1)
        kw_s = dict(n_estimators=700, learning_rate=0.05, num_leaves=47, min_child_samples=40, subsample=0.85, subsample_freq=1, colsample_bytree=0.85, n_jobs=6, verbose=-1)
        self.g_med = lgb.LGBMRegressor(objective="regression", random_state=self.seed + 10, **kw_s).fit(
            X_tr_s, y_tr_s, eval_set=[(X_es_s, y_es_s)], callbacks=[lgb.early_stopping(35, verbose=False)]
        )
        self.g_lo = lgb.LGBMRegressor(objective="quantile", alpha=0.10, random_state=self.seed + 11, **kw_s).fit(
            X_tr_s, y_tr_s, eval_set=[(X_es_s, y_es_s)], callbacks=[lgb.early_stopping(35, verbose=False)]
        )
        self.g_hi = lgb.LGBMRegressor(objective="quantile", alpha=0.90, random_state=self.seed + 12, **kw_s).fit(
            X_tr_s, y_tr_s, eval_set=[(X_es_s, y_es_s)], callbacks=[lgb.early_stopping(35, verbose=False)]
        )
        return self

    def predict(self, tab_x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        N = len(tab_x)
        lrul_hat = self.rul_med.predict(tab_x).astype(np.float32)
        lrul_sig = np.clip((self.rul_hi.predict(tab_x) - self.rul_lo.predict(tab_x)) / 2.563, 0.04, 2.0).astype(np.float32)
        X_s = self._expand_shape_X(tab_x)
        g_hat_raw = self.g_med.predict(X_s).reshape(N, self.m_pred).astype(np.float32)
        g_sig_raw = np.clip((self.g_hi.predict(X_s) - self.g_lo.predict(X_s)) / 2.563, 0.015, 1.0).reshape(N, self.m_pred).astype(np.float32)
        if self.use_pinning:
            g_hat = np.concatenate([g_hat_raw, np.zeros((N, 1), dtype=np.float32)], axis=1)
            g_sig = np.concatenate([g_sig_raw, np.full((N, 1), 0.015, dtype=np.float32)], axis=1)
        else:
            g_hat, g_sig = g_hat_raw, g_sig_raw
        return lrul_hat, lrul_sig, g_hat, g_sig


def _calibrate_posthoc_gaussian_on_es(
    es_lrul: np.ndarray, es_g: np.ndarray, lr_p: np.ndarray, lr_s: np.ndarray, g_p: np.ndarray, g_s: np.ndarray
) -> Tuple[float, float]:
    best_r, br_c = 1.0, float("inf")
    for gr in DISP_GRID:
        c = float(np.mean(crps_gaussian_1d(es_lrul, lr_p, lr_s * gr)))
        if c < br_c:
            br_c, best_r = c, gr
    best_g, bg_c = 1.0, float("inf")
    yt, yp, ys = es_g[:, :-1], g_p[:, :-1], g_s[:, :-1]
    for gg in DISP_GRID:
        c = float(np.mean([crps_gaussian_1d(yt[:, m], yp[:, m], ys[:, m] * gg) for m in range(yt.shape[1])]))
        if c < bg_c:
            bg_c, best_g = c, gg
    return best_r, best_g


def _calibrate_posthoc_ensemble_on_es(
    es_lrul: np.ndarray, es_g: np.ndarray, es_rul_s: np.ndarray, es_g_s: np.ndarray
) -> Tuple[float, float]:
    lr_s = np.log(np.clip(es_rul_s, 5.0, 20000.0))
    lr_med = np.median(lr_s, axis=1, keepdims=True)
    best_r, br_c = 1.0, float("inf")
    for gr in DISP_GRID:
        c = float(np.mean(crps_ensemble_1d(es_lrul, lr_med + gr * (lr_s - lr_med))))
        if c < br_c:
            br_c, best_r = c, gr
    g_med = np.median(es_g_s[:, :, :-1], axis=1, keepdims=True)
    yt = es_g[:, :-1]
    best_g, bg_c = 1.0, float("inf")
    for gg in DISP_GRID:
        gs_cal = g_med + gg * (es_g_s[:, :, :-1] - g_med)
        c = float(np.mean([crps_ensemble_1d(yt[:, m], gs_cal[:, :, m]) for m in range(yt.shape[1])]))
        if c < bg_c:
            bg_c, best_g = c, gg
    return best_r, best_g


def _apply_posthoc_ensemble_scale(
    rul_s: np.ndarray, g_s: np.ndarray, gamma_r: float, gamma_g: float
) -> Tuple[np.ndarray, np.ndarray]:
    lr_s = np.log(np.clip(rul_s, 5.0, 20000.0))
    lr_med = np.median(lr_s, axis=1, keepdims=True)
    rul_out = np.exp(np.clip(lr_med + gamma_r * (lr_s - lr_med), np.log(10.0), np.log(10000.0)))
    g_med = np.median(g_s, axis=1, keepdims=True)
    g_out = g_med + gamma_g * (g_s - g_med)
    return rul_out.astype(np.float32), g_out.astype(np.float32)


def _train_deterministic_torch(
    model: nn.Module,
    tr_sx: np.ndarray, tr_sm: np.ndarray, tr_tx: np.ndarray, tr_y: np.ndarray,
    es_sx: np.ndarray, es_sm: np.ndarray, es_tx: np.ndarray, es_lrul: np.ndarray, es_g: np.ndarray,
    max_epochs: int = 140, batch_size: int = 192, lr: float = 1.8e-3, eval_every: int = 10, patience_checks: int = 5,
) -> Tuple[nn.Module, np.ndarray, np.ndarray, float]:
    """Exact training & ES parity across ALL neural models (max_epochs=140, bs=192, patience=50, wd=6e-4, 0.35/0.65 ES)."""
    model = model.to(DEVICE)
    is_pinned = bool(getattr(model, "use_pinning", False))
    y_mu, y_sd = _fit_target_scaler_global_shape(tr_y)
    tr_yn = ((tr_y - y_mu) / y_sd).astype(np.float32)
    sd_tau, sd_g = float(y_sd[0]), float(y_sd[1])

    tr_t = tuple(torch.from_numpy(a).to(DEVICE) for a in (tr_sx, tr_sm, tr_tx, tr_yn))
    es_t = tuple(torch.from_numpy(a).to(DEVICE) for a in (es_sx, es_sm, es_tx))

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=6e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=lr * 0.03)
    best_val, best_state, no_imp = float("inf"), None, 0
    t0 = time.time()
    N_tr = len(tr_sx)

    for ep in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(N_tr, device=DEVICE)
        for i0 in range(0, N_tr, batch_size):
            idx = perm[i0 : i0 + batch_size]
            sx, sm, tx, yn = (t[idx] for t in tr_t)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=USE_BF16_AMP, dtype=torch.bfloat16):
                mu_p, sig_p = model(sx, sm, tx)
                diff = yn.float() - mu_p.float()
                mse = TAU_SHARE * (diff[:, 0] ** 2).mean() + (1.0 - TAU_SHARE) * (diff[:, 1:] ** 2).mean()
                err_d = diff.detach() ** 2
                nll_all = 0.5 * err_d / (sig_p.float() ** 2) + torch.log(sig_p.float())
                nll = TAU_SHARE * nll_all[:, 0].mean() + (1.0 - TAU_SHARE) * nll_all[:, 1:].mean()
                loss = mse + 0.25 * nll
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        if ep % eval_every == 0 or ep == max_epochs:
            model.eval()
            with torch.no_grad():
                mu_e, _ = model(*es_t)
                mu_np = mu_e.float().cpu().numpy() * y_sd + y_mu
            v_tau = float(np.mean((mu_np[:, 0] - es_lrul) ** 2)) / (sd_tau ** 2)
            g_pred_int = mu_np[:, 1:] if is_pinned else mu_np[:, 1:-1]
            v_g = float(np.mean((g_pred_int - es_g[:, :-1]) ** 2)) / (sd_g ** 2)
            val_score = TAU_SHARE * v_tau + (1.0 - TAU_SHARE) * v_g
            if val_score < best_val - 1e-5:
                best_val = val_score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= patience_checks:
                    break

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    return model, y_mu, y_sd, time.time() - t0


def _predict_deterministic_torch(
    model: nn.Module, sx: np.ndarray, sm: np.ndarray, tx: np.ndarray, y_mu: np.ndarray, y_sd: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    model.eval()
    is_pinned = bool(getattr(model, "use_pinning", False))
    sx_t, sm_t, tx_t = torch.from_numpy(sx).to(DEVICE), torch.from_numpy(sm).to(DEVICE), torch.from_numpy(tx).to(DEVICE)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        mu_n, sig_n = model(sx_t, sm_t, tx_t)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    ms_c = 1000.0 * (time.perf_counter() - t0) / max(len(sx), 1)
    mu = mu_n.float().cpu().numpy() * y_sd + y_mu
    sig = sig_n.float().cpu().numpy() * y_sd
    g_mu_raw = mu[:, 1:]
    g_sig_raw = np.clip(sig[:, 1:], 0.015, 1.0)
    if is_pinned:
        N = len(mu)
        g_mu = np.concatenate([g_mu_raw, np.zeros((N, 1), dtype=np.float32)], axis=1)
        g_sig = np.concatenate([g_sig_raw, np.full((N, 1), 0.015, dtype=np.float32)], axis=1)
    else:
        g_mu, g_sig = g_mu_raw, g_sig_raw
    return mu[:, 0], np.clip(sig[:, 0], 0.04, 2.0), g_mu, g_sig, ms_c


def _train_generative_torch(
    model: nn.Module,
    kind: str,
    tr_sx: np.ndarray, tr_sm: np.ndarray, tr_tx: np.ndarray, tr_y: np.ndarray,
    es_sx: np.ndarray, es_sm: np.ndarray, es_tx: np.ndarray, es_lrul: np.ndarray, es_g: np.ndarray,
    es_soh_pad: Optional[np.ndarray] = None,
    max_epochs: int = 140, batch_size: int = 192, lr: float = 1.8e-3, eval_every: int = 10, patience_checks: int = 5,
) -> Tuple[nn.Module, np.ndarray, np.ndarray, float]:
    model = model.to(DEVICE)
    if kind == "fixed_grid":
        y_mu = np.mean(tr_y, axis=0).astype(np.float32)
        sd_all = max(float(np.std(tr_y - y_mu[None, :])), 1e-4)
        y_sd = np.full(tr_y.shape[1], sd_all, dtype=np.float32)
    else:
        y_mu, y_sd = _fit_target_scaler_global_shape(tr_y)
    tr_yn = ((tr_y - y_mu) / y_sd).astype(np.float32)
    sd_tau, sd_g = float(y_sd[0]), float(y_sd[1])

    tr_t = tuple(torch.from_numpy(a).to(DEVICE) for a in (tr_sx, tr_sm, tr_tx, tr_yn))
    es_t = tuple(torch.from_numpy(a).to(DEVICE) for a in (es_sx, es_sm, es_tx))
    y_mu_t, y_sd_t = torch.from_numpy(y_mu).to(DEVICE), torch.from_numpy(y_sd).to(DEVICE)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=6e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=lr * 0.03)
    best_val, best_state, no_imp = float("inf"), None, 0
    t0 = time.time()
    N_tr = len(tr_sx)
    # Fair V2 parity: DDIM evaluates ES with its full 50 test steps!
    es_steps = 50 if kind == "ddim" else 10

    for ep in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(N_tr, device=DEVICE)
        for i0 in range(0, N_tr, batch_size):
            idx = perm[i0 : i0 + batch_size]
            sx, sm, tx, yn = (t[idx] for t in tr_t)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=USE_BF16_AMP, dtype=torch.bfloat16):
                loss = model.diffusion_loss(sx, sm, tx, yn) if kind == "ddim" else model.flow_matching_loss(sx, sm, tx, yn)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        if ep % eval_every == 0 or ep == max_epochs:
            model.eval()
            if kind == "fixed_grid":
                soh_s = model.sample_soh_grid(*es_t, y_mu_t, y_sd_t, n_samples=16, n_steps=10, seed=1234).cpu().numpy()
                val_score = float(np.mean((np.median(soh_s, axis=1) - es_soh_pad) ** 2)) / (sd_tau ** 2)
            else:
                rul_s, g_s = model.sample_trajectories(*es_t, y_mu_t, y_sd_t, n_samples=16, n_steps=es_steps, seed=1234)
                lrul_med = np.median(np.log(rul_s.cpu().numpy()), axis=1)
                g_med = np.median(g_s.cpu().numpy(), axis=1)
                v_tau = float(np.mean((lrul_med - es_lrul) ** 2)) / (sd_tau ** 2)
                v_g = float(np.mean((g_med[:, :-1] - es_g[:, :-1]) ** 2)) / (sd_g ** 2)
                val_score = TAU_SHARE * v_tau + (1.0 - TAU_SHARE) * v_g
            if val_score < best_val - 1e-5:
                best_val = val_score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= patience_checks:
                    break

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    return model, y_mu, y_sd, time.time() - t0


def _sample_generative_torch(
    model: nn.Module, kind: str, sx: np.ndarray, sm: np.ndarray, tx: np.ndarray,
    y_mu: np.ndarray, y_sd: np.ndarray, n_samples: int, n_steps: int, seed: int, soh_k: Optional[np.ndarray] = None,
    return_raw_grid: bool = False,
):
    model.eval()
    sx_t, sm_t, tx_t = torch.from_numpy(sx).to(DEVICE), torch.from_numpy(sm).to(DEVICE), torch.from_numpy(tx).to(DEVICE)
    mu_t, sd_t = torch.from_numpy(y_mu).to(DEVICE), torch.from_numpy(y_sd).to(DEVICE)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    if kind == "fixed_grid":
        soh_grid = model.sample_soh_grid(sx_t, sm_t, tx_t, mu_t, sd_t, n_samples=n_samples, n_steps=n_steps, seed=seed)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ms_c = 1000.0 * (time.perf_counter() - t0) / max(len(sx), 1)
        assert soh_k is not None
        grid_np = soh_grid.cpu().numpy()
        rul_np, g_np = decode_fixed_grid_to_dual_axis_np(grid_np, soh_k)
        if return_raw_grid:
            return rul_np, g_np, ms_c, grid_np
        return rul_np, g_np, ms_c
    rul_s, g_s = model.sample_trajectories(sx_t, sm_t, tx_t, mu_t, sd_t, n_samples=n_samples, n_steps=n_steps, seed=seed)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    ms_c = 1000.0 * (time.perf_counter() - t0) / max(len(sx), 1)
    if return_raw_grid:
        return rul_s.cpu().numpy(), g_s.cpu().numpy(), ms_c, None
    return rul_s.cpu().numpy(), g_s.cpu().numpy(), ms_c


def paired_cell_bootstrap_p(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 0) -> float:
    return paired_cluster_bootstrap_p(a, b, cluster_ids=None, n_boot=n_boot, seed=seed)


def nadeau_bengio_5fold_t_p(fold_means: np.ndarray, test_frac: float = 0.20, n_te_over_n_tr: Optional[float] = None) -> float:
    ratio = NB_OVERLAP_RATIO if n_te_over_n_tr is None else float(n_te_over_n_tr)
    return nadeau_bengio_corrected_t_p(fold_means, n_te_over_n_tr=ratio)


def holm_bonferroni(p_dict: Dict[str, float]) -> Dict[str, float]:
    items = sorted(p_dict.items(), key=lambda kv: kv[1])
    m = len(items)
    out, rmax = {}, 0.0
    for rank, (k, p) in enumerate(items):
        rmax = max(rmax, min(1.0, p * (m - rank)))
        out[k] = round(rmax, 6)
    return out


def _summarize_model_eval(
    SOH_full: np.ndarray, eol_cycle: np.ndarray, knee_cycle: np.ndarray, k_cut: int,
    te_idx: np.ndarray, te_soh_obs: np.ndarray,
    cal_soh_k: np.ndarray, cal_lrul_true: np.ndarray, cal_g_true: np.ndarray,
    te_soh_k: np.ndarray, te_lrul_true: np.ndarray, te_g_true: np.ndarray,
    cal_lrul_pred: np.ndarray, cal_lrul_sig: np.ndarray, cal_g_pred: np.ndarray, cal_g_sig: np.ndarray,
    te_lrul_pred: np.ndarray, te_lrul_sig: np.ndarray, te_g_pred: np.ndarray, te_g_sig: np.ndarray,
    w_tc: np.ndarray, w_cc: np.ndarray, rng_seed: int,
    te_rul_samples: Optional[np.ndarray] = None, te_g_samples: Optional[np.ndarray] = None,
    mc_raw_only: bool = False,
    return_oof_payload: bool = False,
    w_tc_noproxy: Optional[np.ndarray] = None,
    w_cc_noproxy: Optional[np.ndarray] = None,
    compute_rc_bonf: bool = False,
    native_pad_tuple: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
) -> Dict:
    cal_denom = np.clip(cal_soh_k - EOL_THRESH, 0.015, None)[:, None]
    te_denom = np.clip(te_soh_k - EOL_THRESH, 0.015, None)[:, None]
    cal_soh_t = EOL_THRESH + cal_denom * cal_g_true
    cal_soh_p = EOL_THRESH + cal_denom * cal_g_pred
    cal_soh_s = cal_denom * cal_g_sig
    te_soh_t = EOL_THRESH + te_denom * te_g_true
    te_soh_p = EOL_THRESH + te_denom * te_g_pred
    te_soh_s = te_denom * te_g_sig

    rul_true = np.exp(te_lrul_true)
    rul_pred = np.exp(te_lrul_pred)
    rul_ae = np.abs(rul_true - rul_pred)
    rul_ape = 100.0 * rul_ae / np.clip(rul_true, 1.0, None)

    rc_rmse_pp, rc_mae_pp = reconstruct_real_cycle_soh_error(
        SOH_full[te_idx], eol_cycle[te_idx], k_cut, te_soh_k, rul_pred, te_g_pred, censor_at_eol=False
    )
    rc_eol_rmse_pp, _ = reconstruct_real_cycle_soh_error(
        SOH_full[te_idx], eol_cycle[te_idx], k_cut, te_soh_k, rul_pred, te_g_pred, censor_at_eol=True
    )
    shape_rmse_pp = np.sqrt(np.mean(((te_soh_t[:, :-1] - te_soh_p[:, :-1]) * 100.0) ** 2, axis=1))
    eol_bd_err_pp = np.abs(te_soh_p[:, -1] - EOL_THRESH) * 100.0

    g_ext = np.concatenate([np.ones((len(te_g_pred), 1)), te_g_pred], axis=1)
    max_step_jump = np.max(np.diff(g_ext, axis=1), axis=1)
    mono_strict = (max_step_jump > 1e-3).astype(np.float64)
    mono_jagged = (max_step_jump > 1.5e-2).astype(np.float64)
    soh_ext_pp = np.concatenate([te_soh_k[:, None] * 100.0, te_soh_p * 100.0], axis=1)
    tv_rough_pp = np.sum(np.abs(np.diff(soh_ext_pp, n=2, axis=1)), axis=1)

    knee_true = knee_cycle[te_idx].astype(np.float64)
    M_int = SHAPE_M - 1
    N_te = len(te_idx)
    if te_rul_samples is not None and te_g_samples is not None:
        S = te_g_samples.shape[1]
        soh_samples_pp = (EOL_THRESH + te_denom[:, None, :] * te_g_samples) * 100.0
        rul_crps = crps_ensemble_1d(rul_true, te_rul_samples)
        f_crps_pp = np.mean([crps_ensemble_1d(te_soh_t[:, m] * 100.0, soh_samples_pp[:, :, m]) for m in range(M_int)], axis=0)
        e_score_pp = energy_score_ensemble(te_soh_t[:, :M_int] * 100.0, soh_samples_pp[:, :, :M_int])

        knee_samps = np.zeros((N_te, S), dtype=np.float64)
        for i in range(N_te):
            for s in range(S):
                knee_samps[i, s] = extract_full_life_knee(te_soh_obs[i], k_cut, float(te_rul_samples[i, s]), te_g_samples[i, s])
        knee_pred = np.median(knee_samps, axis=1)
        knee_crps = crps_ensemble_1d(knee_true, knee_samps)
        mc_lo = np.quantile(EOL_THRESH + te_denom[:, None, :] * te_g_samples, CONFORMAL_ALPHA / 2.0, axis=1)
        mc_hi = np.quantile(EOL_THRESH + te_denom[:, None, :] * te_g_samples, 1.0 - CONFORMAL_ALPHA / 2.0, axis=1)
    else:
        rng_g = np.random.default_rng(rng_seed)
        S_mc = 64
        lrul_s = te_lrul_pred[:, None] + rng_g.normal(0.0, 1.0, size=(N_te, S_mc)) * te_lrul_sig[:, None]
        rul_s = np.exp(np.clip(lrul_s, np.log(10.0), np.log(10000.0)))
        rul_crps = crps_ensemble_1d(rul_true, rul_s)
        f_crps_pp = np.mean(
            [crps_gaussian_1d(te_soh_t[:, m] * 100.0, te_soh_p[:, m] * 100.0, te_soh_s[:, m] * 100.0) for m in range(M_int)],
            axis=0,
        )
        g_s_ind = te_g_pred[:, None, :] + rng_g.normal(0.0, 1.0, size=(N_te, S_mc, SHAPE_M)) * te_g_sig[:, None, :]
        soh_s_pp = (EOL_THRESH + te_denom[:, None, :] * g_s_ind) * 100.0
        e_score_pp = energy_score_ensemble(te_soh_t[:, :M_int] * 100.0, soh_s_pp[:, :, :M_int])

        z_coh = rng_g.normal(0.0, 1.0, size=(N_te, S_mc, 1))
        g_s_coh = te_g_pred[:, None, :] + z_coh * te_g_sig[:, None, :]
        knee_samps = np.zeros((N_te, S_mc), dtype=np.float64)
        for i in range(N_te):
            for s in range(S_mc):
                knee_samps[i, s] = extract_full_life_knee(te_soh_obs[i], k_cut, float(rul_s[i, s]), g_s_coh[i, s])
        knee_pred = np.median(knee_samps, axis=1)
        knee_crps = crps_ensemble_1d(knee_true, knee_samps)
        mc_lo, mc_hi = None, None

    knee_ae = np.abs(knee_true - knee_pred)
    knee_ape = 100.0 * knee_ae / np.clip(knee_true, 1.0, None)

    if mc_raw_only:
        assert te_rul_samples is not None
        rcp_glob = evaluate_functional_conformal(
            cal_soh_t, cal_soh_p, cal_soh_s, te_soh_t, te_soh_p, te_soh_s,
            alpha=CONFORMAL_ALPHA, mode="mc_raw", mc_lower_te=mc_lo, mc_upper_te=mc_hi, interior_only=True,
        )
        rcp_loc = rcp_glob
        rul_g = evaluate_rul_mc_raw(rul_true, te_rul_samples, alpha=CONFORMAL_ALPHA)
        rul_l = rul_g
    else:
        rcp_glob = evaluate_functional_conformal(
            cal_soh_t, cal_soh_p, cal_soh_s, te_soh_t, te_soh_p, te_soh_s,
            alpha=CONFORMAL_ALPHA, mode="sup_cp", interior_only=True,
        )
        rcp_loc = evaluate_functional_conformal(
            cal_soh_t, cal_soh_p, cal_soh_s, te_soh_t, te_soh_p, te_soh_s,
            alpha=CONFORMAL_ALPHA, mode="guan_lcp", interior_only=True,
            loc_weights_te_cal=w_tc, loc_weights_cal_cal=w_cc,
        )
        rul_g = evaluate_rul_conformal(cal_lrul_true, cal_lrul_pred, cal_lrul_sig, rul_true, te_lrul_pred, te_lrul_sig, alpha=CONFORMAL_ALPHA)
        rul_l = evaluate_rul_conformal(
            cal_lrul_true, cal_lrul_pred, cal_lrul_sig, rul_true, te_lrul_pred, te_lrul_sig,
            alpha=CONFORMAL_ALPHA, loc_weights_te_cal=w_tc, loc_weights_cal_cal=w_cc,
        )
    rcp_const = evaluate_functional_conformal(
        cal_soh_t, cal_soh_p, cal_soh_s, te_soh_t, te_soh_p, te_soh_s, alpha=CONFORMAL_ALPHA, mode="const_sup_cp", interior_only=True
    )
    rcp_marg = evaluate_functional_conformal(
        cal_soh_t, cal_soh_p, cal_soh_s, te_soh_t, te_soh_p, te_soh_s, alpha=CONFORMAL_ALPHA, mode="marginal_cp", interior_only=True
    )

    out = {
        "cell_idx": te_idx,
        "rul_ae": rul_ae,
        "rul_sq": (rul_true - rul_pred) ** 2,
        "rul_ape": rul_ape,
        "rul_crps": rul_crps,
        "rul_glob_cov": rul_g["per_cell_cov"],
        "rul_glob_w": rul_g["per_cell_width"],
        "rul_loc_cov": rul_l["per_cell_cov"],
        "rul_loc_w": rul_l["per_cell_width"],
        "knee_ae": knee_ae,
        "knee_ape": knee_ape,
        "knee_crps": knee_crps,
        "rc_rmse_pp": rc_rmse_pp,
        "rc_eol_rmse_pp": rc_eol_rmse_pp,
        "rc_mae_pp": rc_mae_pp,
        "shape_rmse_pp": shape_rmse_pp,
        "eol_bd_err_pp": eol_bd_err_pp,
        "f_crps_pp": f_crps_pp,
        "e_score_pp": e_score_pp,
        "mono_strict": mono_strict,
        "mono_jagged": mono_jagged,
        "tv_rough_pp": tv_rough_pp,
        "glob_cov": rcp_glob.per_cell_covered,
        "glob_mpiw_pp": rcp_glob.per_cell_width_pp,
        "glob_wink_pp": rcp_glob.per_cell_winkler_pp,
        "loc_cov": rcp_loc.per_cell_covered,
        "loc_mpiw_pp": rcp_loc.per_cell_width_pp,
        "loc_wink_pp": rcp_loc.per_cell_winkler_pp,
        "loc_ess": rcp_loc.mean_ess,
        "const_mpiw_pp": rcp_const.per_cell_width_pp,
        "marg_cov": rcp_marg.per_cell_covered,
    }

    # Optional V2 diagnostics: proxy-free Guan-LCP (excluding t_mask_frac col 39 & q_nom_log col 40)
    if (not mc_raw_only) and (w_tc_noproxy is not None) and (w_cc_noproxy is not None):
        rcp_np = evaluate_functional_conformal(
            cal_soh_t, cal_soh_p, cal_soh_s, te_soh_t, te_soh_p, te_soh_s,
            alpha=CONFORMAL_ALPHA, mode="guan_lcp", interior_only=True,
            loc_weights_te_cal=w_tc_noproxy, loc_weights_cal_cal=w_cc_noproxy,
        )
        out["loc_np_cov"] = rcp_np.per_cell_covered
        out["loc_np_mpiw_pp"] = rcp_np.per_cell_width_pp
    else:
        out["loc_np_cov"] = rcp_loc.per_cell_covered
        out["loc_np_mpiw_pp"] = rcp_loc.per_cell_width_pp

    # Optional V2 diagnostics: real-cycle mapped coverage + Remark 1 Bonferroni union envelope
    if compute_rc_bonf and (not mc_raw_only):
        rc_b = evaluate_real_cycle_bonferroni_envelope(
            SOH_full[te_idx], eol_cycle[te_idx], k_cut,
            cal_soh_k, cal_lrul_true, cal_g_true, cal_lrul_pred, cal_lrul_sig, cal_g_pred, cal_g_sig,
            te_soh_k, te_lrul_pred, te_lrul_sig, te_g_pred, te_g_sig, alpha=CONFORMAL_ALPHA,
        )
        out["naive_rc_cov"] = rc_b["naive_rc_cov"]
        out["bonf_rc_cov"] = rc_b["bonf_rc_cov"]
        out["bonf_rc_mpiw_pp"] = rc_b["bonf_rc_mpiw_pp"]
        out["bonf_rc_mpiw_clip_pp"] = rc_b["bonf_rc_mpiw_clip_pp"]
    else:
        nan_v = np.full(N_te, np.nan, dtype=np.float64)
        out["naive_rc_cov"] = nan_v
        out["bonf_rc_cov"] = nan_v
        out["bonf_rc_mpiw_pp"] = nan_v
        out["bonf_rc_mpiw_clip_pp"] = nan_v

    # Optional V2 diagnostics: native real-cycle CP on FlowBatt_PadGrid
    if native_pad_tuple is not None and (not mc_raw_only):
        c_pt, c_ps, t_pt, t_ps = native_pad_tuple
        nat = evaluate_native_fixed_grid_conformal(c_pt, c_ps, t_pt, t_ps, alpha=CONFORMAL_ALPHA, loc_weights_te_cal=w_tc, loc_weights_cal_cal=w_cc)
        out["native_rc_glob_cov"] = nat["native_glob_cov"]
        out["native_rc_glob_mpiw_pp"] = nat["native_glob_mpiw_pp"]
        out["native_rc_loc_cov"] = nat["native_loc_cov"]
        out["native_rc_loc_mpiw_pp"] = nat["native_loc_mpiw_pp"]

    if return_oof_payload:
        sig_int = np.clip(te_soh_s[:, :-1], 2e-3, None)
        glob_hw = (rcp_glob.q_hat[0] * sig_int) if (not mc_raw_only and len(rcp_glob.q_hat) == 1) else np.zeros_like(sig_int)
        loc_hw = (rcp_loc.q_hat[:, None] * sig_int) if (not mc_raw_only and len(rcp_loc.q_hat) == len(te_idx)) else glob_hw
        out["oof_payload"] = {
            "cell_idx": te_idx,
            "rul_pred": rul_pred.astype(np.float32),
            "rul_lo90": rul_l["lo_cyc"].astype(np.float32),
            "rul_hi90": rul_l["hi_cyc"].astype(np.float32),
            "knee_pred": knee_pred.astype(np.float32),
            "soh_pred": te_soh_p.astype(np.float32),
            "soh_true": te_soh_t.astype(np.float32),
            "soh_k": te_soh_k.astype(np.float32),
            "glob_hw": glob_hw.astype(np.float32),
            "loc_hw": loc_hw.astype(np.float32),
            "mc_lo": mc_lo.astype(np.float32) if mc_lo is not None else np.zeros_like(te_soh_p, dtype=np.float32),
            "mc_hi": mc_hi.astype(np.float32) if mc_hi is not None else np.zeros_like(te_soh_p, dtype=np.float32),
            "g_samples_sub": te_g_samples[:, :16, :].astype(np.float32) if te_g_samples is not None else np.zeros((len(te_idx), 1, SHAPE_M), dtype=np.float32),
            "rul_samples_sub": te_rul_samples[:, :16].astype(np.float32) if te_rul_samples is not None else np.zeros((len(te_idx), 1), dtype=np.float32),
        }
    return out


def run_benchmark_suite(
    d: Dict[str, np.ndarray],
    split_key: str,
    seeds: List[int],
    use_groups: bool = False,
    run_var_k_seeds: Optional[List[int]] = None,
    save_oof_seed: Optional[int] = None,
) -> Tuple[Dict, Dict, Optional[Dict]]:
    X_early, QV_early, SOH_full = d["X_early"], d["QV_early"], d["SOH_full"]
    eol_cycle, knee_cycle, cohort_id, q_init = d["eol_cycle"], d["knee_cycle"], d["cohort_id"], d["q_init"]
    rep_group = d["replicate_group"]
    group_ids = rep_group if use_groups else None

    # Use 5 independent label-blind splits (fold_id_multi / fold_id_group_multi) when present!
    multi_key = f"{split_key}_multi"
    fold_id_multi = d[multi_key] if multi_key in d else np.repeat(d[split_key][None, :], len(seeds), axis=0)

    model_names = [
        "LightGBM_Direct",
        "ResMLP_Direct",
        "BiGRU_Seq2Traj",
        "PatchTransformer",
        "FlowBatt_PadGrid_MC",
        "FlowBatt_PadGrid_CP",
        "DDIM_Diffusion_50",
        "DualAxis_VanillaCFM_MC",
        "DualAxis_VanillaCFM_CP",
        "FlowLife_CP",
    ]
    # Clean non-duplicate 7 unique comparator family for Holm-Bonferroni!
    unique_comps = [
        "LightGBM_Direct",
        "ResMLP_Direct",
        "BiGRU_Seq2Traj",
        "PatchTransformer",
        "FlowBatt_PadGrid_CP",
        "DDIM_Diffusion_50",
        "DualAxis_VanillaCFM_CP",
    ]
    var_k_models = ["LightGBM_Direct", "BiGRU_Seq2Traj", "PatchTransformer", "DDIM_Diffusion_50", "FlowLife_CP"]
    var_k_seed_set = set(run_var_k_seeds or [])

    seed_results: Dict[int, Dict[str, List[Dict]]] = {k: {m: [] for m in model_names} for k in K_EVAL_LIST}
    var_k_seed_results: Dict[int, Dict[str, List[Dict]]] = {k: {m: [] for m in var_k_models} for k in VAR_K_SCAN_LIST}
    native_pad_seed_recs: Dict[int, List[Dict]] = {k: [] for k in K_EVAL_LIST}

    cell_boot_keys = ("rc_rmse_pp", "rc_eol_rmse_pp", "shape_rmse_pp", "f_crps_pp", "e_score_pp", "rul_ae", "knee_ae", "tv_rough_pp")
    block_boot_keys = ("glob_mpiw_pp", "loc_mpiw_pp", "glob_wink_pp", "loc_wink_pp")
    cell_metrics_by_k: Dict[int, Dict[str, Dict[str, List[np.ndarray]]]] = {
        k: {m: {key: [] for key in cell_boot_keys} for m in model_names} for k in K_EVAL_LIST
    }
    cell_order_by_k: Dict[int, Optional[np.ndarray]] = {k: None for k in K_EVAL_LIST}
    # Store all (seed, fold) block means -> m = 5*5 = 25 paired folds for corrected repeated-CV Nadeau-Bengio!
    fold_block_by_k: Dict[int, Dict[str, Dict[str, List[float]]]] = {
        k: {m: {key: [] for key in block_boot_keys} for m in model_names} for k in K_EVAL_LIST
    }
    param_counts: Dict[str, int] = {}
    train_times: Dict[str, List[float]] = {m: [] for m in model_names}
    infer_ms_by_k: Dict[int, Dict[str, List[float]]] = {k: {m: [] for m in model_names} for k in K_EVAL_LIST}
    oof_store: Dict[str, List[Dict]] = {
        "FlowLife_CP_K100": [],
        "FlowLife_CP_K50": [],
        "DualAxis_VanillaCFM_MC_K100": [],
        "FlowBatt_PadGrid_CP_K100": [],
    }

    for s_idx, seed in enumerate(seeds):
        fold_id = fold_id_multi[s_idx % len(fold_id_multi)]
        do_var_k = seed in var_k_seed_set
        k_eval_this = VAR_K_SCAN_LIST if do_var_k else K_EVAL_LIST
        print(f"\n==================== [{split_key}] SEED {seed} (split#{s_idx}, K_eval={k_eval_this}) ====================")
        fold_collect: Dict[int, Dict[str, List[Dict]]] = {k: {m: [] for m in model_names} for k in K_EVAL_LIST}
        var_k_collect: Dict[int, Dict[str, List[Dict]]] = {k: {m: [] for m in var_k_models} for k in VAR_K_SCAN_LIST}
        nat_pad_fold: Dict[int, List[Dict]] = {k: [] for k in K_EVAL_LIST}

        for fold in range(N_OUTER_FOLDS):
            t_fold0 = time.time()
            tr_idx, es_idx, cal_idx, te_idx = _split_fold_4way(
                fold_id, cohort_id, test_fold=fold, group_ids=group_ids, rng_salt=s_idx
            )
            ds_tr = _build_multi_k_dataset(tr_idx, X_early, QV_early, SOH_full, eol_cycle, q_init, TRAIN_K_GRID, is_eval=False)
            ds_es = _build_multi_k_dataset(es_idx, X_early, QV_early, SOH_full, eol_cycle, q_init, K_EVAL_LIST, is_eval=False)
            sc = _fit_feature_scalers(ds_tr["seq_x"], ds_tr["seq_m"], ds_tr["tab_x"])
            tr_sx, tr_tx = _apply_scalers(ds_tr["seq_x"], ds_tr["seq_m"], ds_tr["tab_x"], sc)
            es_sx, es_tx = _apply_scalers(ds_es["seq_x"], ds_es["seq_m"], ds_es["tab_x"], sc)

            # Unified Dirichlet-pinned target (tau + 31 interior shape nodes -> exact g(1)=0 parity for ALL dual-axis models!)
            tr_y_pin = np.concatenate([ds_tr["log_rul"][:, None], ds_tr["g_int"]], axis=-1)

            eval_packs = {}
            for k_ev in k_eval_this:
                ds_tr_k = _build_multi_k_dataset(tr_idx, X_early, QV_early, SOH_full, eol_cycle, q_init, [k_ev], is_eval=False)
                # Strictly causal evaluation gating (is_eval=True: NEVER touches eol_cycle!)
                ds_ca = _build_multi_k_dataset(cal_idx, X_early, QV_early, SOH_full, eol_cycle, q_init, [k_ev], is_eval=True)
                ds_te = _build_multi_k_dataset(te_idx, X_early, QV_early, SOH_full, eol_cycle, q_init, [k_ev], is_eval=True)
                _, tk_tx = _apply_scalers(ds_tr_k["seq_x"], ds_tr_k["seq_m"], ds_tr_k["tab_x"], sc)
                ca_sx, ca_tx = _apply_scalers(ds_ca["seq_x"], ds_ca["seq_m"], ds_ca["tab_x"], sc)
                te_sx, te_tx = _apply_scalers(ds_te["seq_x"], ds_te["seq_m"], ds_te["tab_x"], sc)
                kern = fit_symmetric_loc_kernel(tk_tx, n_components=6, k_nn_frac=0.06, eta_floor=0.02)
                w_tc = kern.kernel_matrix(te_tx, ca_tx)
                w_cc = kern.kernel_matrix(ca_tx, ca_tx)
                # Proxy-free kernel excluding t_mask_frac (col 39) & q_nom_log (col 40)
                kern_np = fit_symmetric_loc_kernel(tk_tx[:, NOPROXY_TAB_COLS], n_components=6, k_nn_frac=0.06, eta_floor=0.02)
                w_tc_np = kern_np.kernel_matrix(te_tx[:, NOPROXY_TAB_COLS], ca_tx[:, NOPROXY_TAB_COLS])
                w_cc_np = kern_np.kernel_matrix(ca_tx[:, NOPROXY_TAB_COLS], ca_tx[:, NOPROXY_TAB_COLS])
                eval_packs[k_ev] = (ds_ca, ca_sx, ca_tx, ds_te, te_sx, te_tx, w_tc, w_cc, w_tc_np, w_cc_np)

            def _record(k_ev: int, mname: str, res_dict: Dict) -> None:
                if k_ev in K_EVAL_LIST:
                    fold_collect[k_ev][mname].append(res_dict)
                    for bk in block_boot_keys:
                        v = res_dict[bk]
                        fin = v[np.isfinite(v)]
                        fold_block_by_k[k_ev][mname][bk].append(float(np.mean(fin)) if len(fin) > 0 else float("nan"))
                    if mname == "FlowBatt_PadGrid_CP" and "native_rc_glob_cov" in res_dict:
                        nat_pad_fold[k_ev].append({
                            "cell_idx": res_dict["cell_idx"],
                            "native_rc_glob_cov": res_dict["native_rc_glob_cov"],
                            "native_rc_glob_mpiw_pp": res_dict["native_rc_glob_mpiw_pp"],
                            "native_rc_loc_cov": res_dict["native_rc_loc_cov"],
                            "native_rc_loc_mpiw_pp": res_dict["native_rc_loc_mpiw_pp"],
                        })
                if do_var_k and mname in var_k_models:
                    var_k_collect[k_ev][mname].append(res_dict)
                if save_oof_seed is not None and seed == save_oof_seed and "oof_payload" in res_dict:
                    key_o = f"{mname}_K{k_ev}"
                    if key_o in oof_store:
                        oof_store[key_o].append(res_dict["oof_payload"])

            # 1. Fair LightGBM_Direct (Tabular-50, pinned g(1)=0 parity!)
            set_seed(seed * 10000 + fold * 100 + 1)
            tm0 = time.time()
            lgb_m = FairLGBMDirectModel(seed=seed * 10 + fold, use_pinning=True).fit(
                tr_tx, ds_tr["log_rul"], ds_tr["g_true"], es_tx, ds_es["log_rul"], ds_es["g_true"]
            )
            train_times["LightGBM_Direct"].append(time.time() - tm0)
            param_counts["LightGBM_Direct"] = -1
            es_lr_p, es_lr_s, es_g_p, es_g_s = lgb_m.predict(es_tx)
            gr, gg = _calibrate_posthoc_gaussian_on_es(ds_es["log_rul"], ds_es["g_true"], es_lr_p, es_lr_s, es_g_p, es_g_s)
            for k_ev, (ds_ca, _, ca_tx, ds_te, _, te_tx, w_tc, w_cc, w_tc_np, w_cc_np) in eval_packs.items():
                c_lr, c_ls, c_g, c_gs = lgb_m.predict(ca_tx)
                ti0 = time.perf_counter()
                t_lr, t_ls, t_g, t_gs = lgb_m.predict(te_tx)
                if k_ev in K_EVAL_LIST:
                    infer_ms_by_k[k_ev]["LightGBM_Direct"].append(1000.0 * (time.perf_counter() - ti0) / max(len(te_tx), 1))
                _record(
                    k_ev, "LightGBM_Direct",
                    _summarize_model_eval(
                        SOH_full, eol_cycle, knee_cycle, k_ev, ds_te["cell_idx"], ds_te["soh_obs_seq"],
                        ds_ca["soh_k"], ds_ca["log_rul"], ds_ca["g_true"], ds_te["soh_k"], ds_te["log_rul"], ds_te["g_true"],
                        c_lr, c_ls * gr, c_g, c_gs * gg, t_lr, t_ls * gr, t_g, t_gs * gg, w_tc, w_cc,
                        rng_seed=seed * 1000 + fold * 100 + k_ev,
                        w_tc_noproxy=w_tc_np, w_cc_noproxy=w_cc_np, compute_rc_bonf=(k_ev in K_EVAL_LIST),
                    ),
                )

            # 2. ResMLP_Direct, 3. Packed BiGRU_Seq2Traj, 4. PatchTransformer (ALL pinned g(1)=0 parity!)
            det_specs = (
                ("ResMLP_Direct", ResMLPDirect(use_pinning=True), 2),
                ("BiGRU_Seq2Traj", BiGRUSeq2Traj(use_pinning=True), 3),
                ("PatchTransformer", PatchTransformerForecaster(use_pinning=True), 4),
            )
            for mname, m_obj, m_id in det_specs:
                set_seed(seed * 10000 + fold * 100 + m_id)
                param_counts[mname] = count_parameters(m_obj)
                mdl, ymu, ysd, dt_s = _train_deterministic_torch(
                    m_obj, tr_sx, ds_tr["seq_m"], tr_tx, tr_y_pin, es_sx, ds_es["seq_m"], es_tx, ds_es["log_rul"], ds_es["g_true"]
                )
                train_times[mname].append(dt_s)
                elr, els, egp, egs, _ = _predict_deterministic_torch(mdl, es_sx, ds_es["seq_m"], es_tx, ymu, ysd)
                gr, gg = _calibrate_posthoc_gaussian_on_es(ds_es["log_rul"], ds_es["g_true"], elr, els, egp, egs)
                for k_ev, (ds_ca, ca_sx, ca_tx, ds_te, te_sx, te_tx, w_tc, w_cc, w_tc_np, w_cc_np) in eval_packs.items():
                    if k_ev not in K_EVAL_LIST and mname not in var_k_models:
                        continue
                    c_lr, c_ls, c_g, c_gs, _ = _predict_deterministic_torch(mdl, ca_sx, ds_ca["seq_m"], ca_tx, ymu, ysd)
                    t_lr, t_ls, t_g, t_gs, ms_c = _predict_deterministic_torch(mdl, te_sx, ds_te["seq_m"], te_tx, ymu, ysd)
                    if k_ev in K_EVAL_LIST:
                        infer_ms_by_k[k_ev][mname].append(ms_c)
                    _record(
                        k_ev, mname,
                        _summarize_model_eval(
                            SOH_full, eol_cycle, knee_cycle, k_ev, ds_te["cell_idx"], ds_te["soh_obs_seq"],
                            ds_ca["soh_k"], ds_ca["log_rul"], ds_ca["g_true"], ds_te["soh_k"], ds_te["log_rul"], ds_te["g_true"],
                            c_lr, c_ls * gr, c_g, c_gs * gg, t_lr, t_ls * gr, t_g, t_gs * gg, w_tc, w_cc,
                            rng_seed=seed * 1000 + fold * 100 + k_ev + m_id * 5,
                            w_tc_noproxy=w_tc_np, w_cc_noproxy=w_cc_np, compute_rc_bonf=(k_ev in K_EVAL_LIST),
                        ),
                    )

            def _run_gen(
                mc_name: Optional[str], cp_name: str, net_fn, kind: str, tr_y_use: np.ndarray, n_steps: int, m_id: int
            ) -> None:
                set_seed(seed * 10000 + fold * 100 + m_id)
                net = net_fn()
                p_cnt = count_parameters(net)
                param_counts[cp_name] = p_cnt
                if mc_name:
                    param_counts[mc_name] = p_cnt
                net, ymu, ysd, dt_g = _train_generative_torch(
                    net, kind, tr_sx, ds_tr["seq_m"], tr_tx, tr_y_use,
                    es_sx, ds_es["seq_m"], es_tx, ds_es["log_rul"], ds_es["g_true"], es_soh_pad=ds_es["soh_pad"],
                )
                train_times[cp_name].append(dt_g)
                if mc_name:
                    train_times[mc_name].append(dt_g)
                es_rs, es_gs, _ = _sample_generative_torch(
                    net, kind, es_sx, ds_es["seq_m"], es_tx, ymu, ysd, 64, n_steps, seed * 100 + fold, soh_k=ds_es["soh_k"]
                )
                gr, gg = _calibrate_posthoc_ensemble_on_es(ds_es["log_rul"], ds_es["g_true"], es_rs, es_gs)

                for k_ev, (ds_ca, ca_sx, ca_tx, ds_te, te_sx, te_tx, w_tc, w_cc, w_tc_np, w_cc_np) in eval_packs.items():
                    if k_ev not in K_EVAL_LIST and cp_name not in var_k_models:
                        continue
                    want_grid = (kind == "fixed_grid") and (k_ev in K_EVAL_LIST)
                    c_rs0, c_gs0, _, c_grid = _sample_generative_torch(
                        net, kind, ca_sx, ds_ca["seq_m"], ca_tx, ymu, ysd, 64, n_steps,
                        seed * 100 + fold * 10 + k_ev, soh_k=ds_ca["soh_k"], return_raw_grid=True,
                    )
                    t_rs0, t_gs0, ms_c, t_grid = _sample_generative_torch(
                        net, kind, te_sx, ds_te["seq_m"], te_tx, ymu, ysd, 64, n_steps,
                        seed * 100 + fold * 10 + k_ev + 1, soh_k=ds_te["soh_k"], return_raw_grid=True,
                    )
                    if k_ev in K_EVAL_LIST:
                        infer_ms_by_k[k_ev][cp_name].append(ms_c)
                    if mc_name and k_ev in K_EVAL_LIST:
                        infer_ms_by_k[k_ev][mc_name].append(ms_c)
                        want_oof_mc = (save_oof_seed is not None and seed == save_oof_seed and f"{mc_name}_K{k_ev}" in oof_store)
                        _record(
                            k_ev, mc_name,
                            _summarize_model_eval(
                                SOH_full, eol_cycle, knee_cycle, k_ev, ds_te["cell_idx"], ds_te["soh_obs_seq"],
                                ds_ca["soh_k"], ds_ca["log_rul"], ds_ca["g_true"], ds_te["soh_k"], ds_te["log_rul"], ds_te["g_true"],
                                np.median(np.log(c_rs0), axis=1), np.clip(np.std(np.log(c_rs0), axis=1), 0.04, 2.0),
                                np.median(c_gs0, axis=1), np.clip(np.std(c_gs0, axis=1), 0.015, 1.0),
                                np.median(np.log(t_rs0), axis=1), np.clip(np.std(np.log(t_rs0), axis=1), 0.04, 2.0),
                                np.median(t_gs0, axis=1), np.clip(np.std(t_gs0, axis=1), 0.015, 1.0),
                                w_tc, w_cc, rng_seed=0, te_rul_samples=t_rs0, te_g_samples=t_gs0,
                                mc_raw_only=True, return_oof_payload=want_oof_mc,
                            ),
                        )
                    c_rs, c_gs = _apply_posthoc_ensemble_scale(c_rs0, c_gs0, gr, gg)
                    t_rs, t_gs = _apply_posthoc_ensemble_scale(t_rs0, t_gs0, gr, gg)
                    want_oof_cp = (save_oof_seed is not None and seed == save_oof_seed and f"{cp_name}_K{k_ev}" in oof_store)
                    nat_tup = (ds_ca["soh_pad"], c_grid, ds_te["soh_pad"], t_grid) if want_grid else None
                    _record(
                        k_ev, cp_name,
                        _summarize_model_eval(
                            SOH_full, eol_cycle, knee_cycle, k_ev, ds_te["cell_idx"], ds_te["soh_obs_seq"],
                            ds_ca["soh_k"], ds_ca["log_rul"], ds_ca["g_true"], ds_te["soh_k"], ds_te["log_rul"], ds_te["g_true"],
                            np.median(np.log(c_rs), axis=1), np.clip(np.std(np.log(c_rs), axis=1), 0.04, 2.0),
                            np.median(c_gs, axis=1), np.clip(np.std(c_gs, axis=1), 0.015, 1.0),
                            np.median(np.log(t_rs), axis=1), np.clip(np.std(np.log(t_rs), axis=1), 0.04, 2.0),
                            np.median(t_gs, axis=1), np.clip(np.std(t_gs, axis=1), 0.015, 1.0),
                            w_tc, w_cc, rng_seed=0, te_rul_samples=t_rs, te_g_samples=t_gs,
                            mc_raw_only=False, return_oof_payload=want_oof_cp,
                            w_tc_noproxy=w_tc_np, w_cc_noproxy=w_cc_np,
                            compute_rc_bonf=(k_ev in K_EVAL_LIST), native_pad_tuple=nat_tup,
                        ),
                    )

            # 5 & 6. FlowBatt_PadGrid (Fixed-Grid M=32 + native real-cycle CP!)
            _run_gen("FlowBatt_PadGrid_MC", "FlowBatt_PadGrid_CP", lambda: FixedGridFlowBattForecaster(grid_m=SHAPE_M), "fixed_grid", ds_tr["soh_pad"], 12, 5)
            # 7. Fixed v-prediction DDIM_Diffusion_50 (pinned g(1)=0 parity!)
            _run_gen(None, "DDIM_Diffusion_50", lambda: DDIMDiffusionForecaster(use_pinning=True), "ddim", tr_y_pin, 50, 6)
            # 8 & 9. DualAxis_VanillaCFM (pinned g(1)=0 parity -> cleanly isolates C1-GP + Sobolev-H1 + Logit-Normal!)
            _run_gen("DualAxis_VanillaCFM_MC", "DualAxis_VanillaCFM_CP", lambda: ConditionalFlowForecaster(mode="unconstrained", use_pinning=True), "flow", tr_y_pin, 12, 7)
            # 10. FlowLife_CP (PROPOSED FULL) — fixed salt 0 so Step 5 & Step 6 match identically on identical splits!
            _run_gen(None, "FlowLife_CP", lambda: ConditionalFlowForecaster(mode="sobolev_gp"), "flow", tr_y_pin, 12, 0)

            GLOBAL_HW_GUARD.check(f"main_{split_key}_s{seed}_f{fold}")
            print(f"    [{split_key} s={seed} fold={fold+1}/{N_OUTER_FOLDS}] completed in {time.time() - t_fold0:.1f}s", flush=True)

        # Pool 5 blind test folds for this seed
        def _pool_list(flist: List[Dict]) -> Tuple[Dict, Dict[str, np.ndarray], np.ndarray]:
            c_all = np.concatenate([x["cell_idx"] for x in flist])
            order = np.argsort(c_all)
            c_ord_idx = c_all[order]
            arrs = {
                ka: np.concatenate([x[ka] for x in flist])[order]
                for ka in (
                    "rc_rmse_pp", "rc_eol_rmse_pp", "rc_mae_pp", "shape_rmse_pp", "eol_bd_err_pp",
                    "f_crps_pp", "e_score_pp", "rul_ae", "rul_sq", "rul_ape", "rul_crps",
                    "rul_glob_cov", "rul_glob_w", "rul_loc_cov", "rul_loc_w",
                    "knee_ae", "knee_ape", "knee_crps", "mono_strict", "mono_jagged", "tv_rough_pp",
                    "glob_cov", "glob_mpiw_pp", "glob_wink_pp", "loc_cov", "loc_mpiw_pp", "loc_wink_pp",
                    "loc_np_cov", "loc_np_mpiw_pp", "const_mpiw_pp", "marg_cov",
                    "naive_rc_cov", "bonf_rc_cov", "bonf_rc_mpiw_pp", "bonf_rc_mpiw_clip_pp",
                )
            }
            def _fin_mean(a: np.ndarray) -> float:
                f = a[np.isfinite(a)]
                return float(np.mean(f)) if len(f) > 0 else float("nan")

            c_ord = cohort_id[c_ord_idx]
            by_coh, g_covs_c, l_covs_c, np_covs_c = {}, [], [], []
            for ci in range(len(COHORTS)):
                mc = c_ord == ci
                if not np.any(mc):
                    continue
                gc_i = float(np.mean(arrs["glob_cov"][mc]))
                lc_i = float(np.mean(arrs["loc_cov"][mc]))
                npc_i = float(np.mean(arrs["loc_np_cov"][mc]))
                g_covs_c.append(gc_i); l_covs_c.append(lc_i); np_covs_c.append(npc_i)
                by_coh[COHORTS[ci]] = {
                    "n": int(np.sum(mc)),
                    "rc_rmse_pp": round(float(np.mean(arrs["rc_rmse_pp"][mc])), 3),
                    "shape_rmse_pp": round(float(np.mean(arrs["shape_rmse_pp"][mc])), 3),
                    "f_crps_pp": round(float(np.mean(arrs["f_crps_pp"][mc])), 3),
                    "rul_mae": round(float(np.mean(arrs["rul_ae"][mc])), 1),
                    "glob_picp90": round(gc_i, 4),
                    "loc_picp90": round(lc_i, 4),
                    "loc_mpiw90_pp": round(_fin_mean(arrs["loc_mpiw_pp"][mc]), 3),
                    "loc_noproxy_picp90": round(npc_i, 4),
                }

            # Explicit Non-SDU (genuinely grouped MATR+Tongji+SNL) & Tongji+SNL subsets!
            by_sub = {}
            for sub_name, smask in [
                ("non_sdu_grouped", c_ord != 2),
                ("tongji_snl_grouped", (c_ord == 1) | (c_ord == 3)),
            ]:
                if np.any(smask):
                    by_sub[sub_name] = {
                        "n": int(np.sum(smask)),
                        "rc_rmse_pp": round(float(np.mean(arrs["rc_rmse_pp"][smask])), 4),
                        "shape_rmse_pp": round(float(np.mean(arrs["shape_rmse_pp"][smask])), 4),
                        "f_crps_pp": round(float(np.mean(arrs["f_crps_pp"][smask])), 4),
                        "e_score_pp": round(float(np.mean(arrs["e_score_pp"][smask])), 4),
                        "rul_mae": round(float(np.mean(arrs["rul_ae"][smask])), 2),
                        "loc_jt_picp90": round(float(np.mean(arrs["loc_cov"][smask])), 4),
                        "loc_mpiw90_pp": round(_fin_mean(arrs["loc_mpiw_pp"][smask]), 4),
                    }

            rec_s = {
                "n_cells": int(len(c_all)),
                "rc_rmse_pp": round(float(np.mean(arrs["rc_rmse_pp"])), 4),
                "rc_eol_rmse_pp": round(float(np.mean(arrs["rc_eol_rmse_pp"])), 4),
                "rc_mae_pp": round(float(np.mean(arrs["rc_mae_pp"])), 4),
                "shape_rmse_pp": round(float(np.mean(arrs["shape_rmse_pp"])), 4),
                "eol_bd_err_pp": round(float(np.mean(arrs["eol_bd_err_pp"])), 4),
                "f_crps_pp": round(float(np.mean(arrs["f_crps_pp"])), 4),
                "e_score_pp": round(float(np.mean(arrs["e_score_pp"])), 4),
                "rul_mae": round(float(np.mean(arrs["rul_ae"])), 2),
                "rul_rmse": round(float(np.sqrt(np.mean(arrs["rul_sq"]))), 2),
                "rul_mape_pct": round(float(np.mean(arrs["rul_ape"])), 2),
                "rul_crps": round(float(np.mean(arrs["rul_crps"])), 2),
                "rul_glob_picp90": round(float(np.mean(arrs["rul_glob_cov"])), 4),
                "rul_glob_mpiw90": round(_fin_mean(arrs["rul_glob_w"]), 1),
                "rul_loc_picp90": round(float(np.mean(arrs["rul_loc_cov"])), 4),
                "rul_loc_mpiw90": round(_fin_mean(arrs["rul_loc_w"]), 1),
                "rul_loc_inf_rate_pct": round(100.0 * float(np.mean(~np.isfinite(arrs["rul_loc_w"]))), 3),
                "knee_mae": round(float(np.mean(arrs["knee_ae"])), 2),
                "knee_mape_pct": round(float(np.mean(arrs["knee_ape"])), 2),
                "knee_crps": round(float(np.mean(arrs["knee_crps"])), 2),
                "glob_jt_picp90": round(float(np.mean(arrs["glob_cov"])), 4),
                "glob_mpiw90_pp": round(_fin_mean(arrs["glob_mpiw_pp"]), 4),
                "glob_winkler90_pp": round(_fin_mean(arrs["glob_wink_pp"]), 4),
                "glob_worst_cohort_picp90": round(min(g_covs_c), 4),
                "glob_cohort_gap_pp": round(100.0 * (max(g_covs_c) - min(g_covs_c)), 2),
                "loc_jt_picp90": round(float(np.mean(arrs["loc_cov"])), 4),
                "loc_mpiw90_pp": round(_fin_mean(arrs["loc_mpiw_pp"]), 4),
                "loc_winkler90_pp": round(_fin_mean(arrs["loc_wink_pp"]), 4),
                "loc_inf_rate_pct": round(100.0 * float(np.mean(~np.isfinite(arrs["loc_mpiw_pp"]))), 3),
                "loc_worst_cohort_picp90": round(min(l_covs_c), 4),
                "loc_cohort_gap_pp": round(100.0 * (max(l_covs_c) - min(l_covs_c)), 2),
                "loc_mean_ess": round(float(np.mean([x["loc_ess"] for x in flist])), 1),
                "loc_noproxy_jt_picp90": round(float(np.mean(arrs["loc_np_cov"])), 4),
                "loc_noproxy_mpiw90_pp": round(_fin_mean(arrs["loc_np_mpiw_pp"]), 4),
                "loc_noproxy_worst_picp90": round(min(np_covs_c), 4),
                "const_mpiw90_pp": round(_fin_mean(arrs["const_mpiw_pp"]), 4),
                "marg_cp_joint_picp90": round(float(np.mean(arrs["marg_cov"])), 4),
                "naive_rc_picp90": round(_fin_mean(arrs["naive_rc_cov"]), 4),
                "bonf_rc_picp90": round(_fin_mean(arrs["bonf_rc_cov"]), 4),
                "bonf_rc_mpiw90_pp": round(_fin_mean(arrs["bonf_rc_mpiw_pp"]), 4),
                "bonf_rc_mpiw90_clip_pp": round(_fin_mean(arrs["bonf_rc_mpiw_clip_pp"]), 4),
                "mono_strict_pct": round(100.0 * float(np.mean(arrs["mono_strict"])), 2),
                "mono_jagged_pct": round(100.0 * float(np.mean(arrs["mono_jagged"])), 2),
                "tv_rough_pp": round(float(np.mean(arrs["tv_rough_pp"])), 3),
                "by_cohort": by_coh,
                "by_subset": by_sub,
            }
            return rec_s, arrs, c_ord_idx

        for k_ev in K_EVAL_LIST:
            print(f"\n  [{split_key} | Seed {seed} | K={k_ev} Pooled 5-Fold Blind Test]")
            for mname in model_names:
                rec_s, arrs, c_ord_idx = _pool_list(fold_collect[k_ev][mname])
                if cell_order_by_k[k_ev] is None:
                    cell_order_by_k[k_ev] = c_ord_idx
                seed_results[k_ev][mname].append(rec_s)
                for bk in cell_boot_keys:
                    cell_metrics_by_k[k_ev][mname][bk].append(arrs[bk])
                print(
                    f"    {mname:22s} | RC={rec_s['rc_rmse_pp']:4.2f}({rec_s['rc_eol_rmse_pp']:4.2f}) | Sh={rec_s['shape_rmse_pp']:.3f} | "
                    f"F-CRPS={rec_s['f_crps_pp']:.3f} | ES={rec_s['e_score_pp']:4.2f} | RUL={rec_s['rul_mae']:5.1f} | Kn={rec_s['knee_mae']:4.1f} | "
                    f"L={rec_s['loc_jt_picp90']:.3f}(W={rec_s['loc_mpiw90_pp']:4.2f},SNL={rec_s['by_cohort']['SNL']['loc_picp90']:.2f})"
                )
            if nat_pad_fold[k_ev]:
                nc_g = np.concatenate([x["native_rc_glob_cov"] for x in nat_pad_fold[k_ev]])
                nw_g = np.concatenate([x["native_rc_glob_mpiw_pp"] for x in nat_pad_fold[k_ev]])
                nc_l = np.concatenate([x["native_rc_loc_cov"] for x in nat_pad_fold[k_ev]])
                nw_l = np.concatenate([x["native_rc_loc_mpiw_pp"] for x in nat_pad_fold[k_ev]])
                native_pad_seed_recs[k_ev].append({
                    "native_rc_glob_picp90": float(np.mean(nc_g)),
                    "native_rc_glob_mpiw90_pp": float(np.mean(nw_g[np.isfinite(nw_g)])),
                    "native_rc_loc_picp90": float(np.mean(nc_l)),
                    "native_rc_loc_mpiw90_pp": float(np.mean(nw_l[np.isfinite(nw_l)])),
                })

        if do_var_k:
            for k_ev in VAR_K_SCAN_LIST:
                for mname in var_k_models:
                    rec_s, _, _ = _pool_list(var_k_collect[k_ev][mname])
                    var_k_seed_results[k_ev][mname].append(rec_s)

    scalar_keys = [
        "rc_rmse_pp", "rc_eol_rmse_pp", "rc_mae_pp", "shape_rmse_pp", "eol_bd_err_pp", "f_crps_pp", "e_score_pp",
        "rul_mae", "rul_rmse", "rul_mape_pct", "rul_crps",
        "rul_glob_picp90", "rul_glob_mpiw90", "rul_loc_picp90", "rul_loc_mpiw90", "rul_loc_inf_rate_pct",
        "knee_mae", "knee_mape_pct", "knee_crps",
        "glob_jt_picp90", "glob_mpiw90_pp", "glob_winkler90_pp", "glob_worst_cohort_picp90", "glob_cohort_gap_pp",
        "loc_jt_picp90", "loc_mpiw90_pp", "loc_winkler90_pp", "loc_inf_rate_pct", "loc_worst_cohort_picp90", "loc_cohort_gap_pp",
        "loc_mean_ess", "loc_noproxy_jt_picp90", "loc_noproxy_mpiw90_pp", "loc_noproxy_worst_picp90",
        "const_mpiw90_pp", "marg_cp_joint_picp90",
        "naive_rc_picp90", "bonf_rc_picp90", "bonf_rc_mpiw90_pp", "bonf_rc_mpiw90_clip_pp",
        "mono_strict_pct", "mono_jagged_pct", "tv_rough_pp",
    ]
    out_by_k = {}
    ddof_use = 1 if len(seeds) > 1 else 0
    for k_ev in K_EVAL_LIST:
        models_sum = {}
        for mname in model_names:
            ms = seed_results[k_ev][mname]
            entry = {
                "params": param_counts[mname],
                "fold_train_s_mean": round(float(np.mean(train_times[mname])), 2),
                "infer_ms_per_cell_mean": round(float(np.mean(infer_ms_by_k[k_ev][mname])), 3),
                "n_cells": ms[0]["n_cells"],
            }
            for sk in scalar_keys:
                vals = [x[sk] for x in ms if x[sk] is not None and np.isfinite(x[sk])]
                entry[f"{sk}_mean"] = round(float(np.mean(vals)), 4) if vals else None
                entry[f"{sk}_std"] = round(float(np.std(vals, ddof=ddof_use if len(vals) > 1 else 0)), 4) if vals else None
            entry["by_cohort_mean"] = {
                c: {
                    mk: round(float(np.nanmean([x["by_cohort"][c][mk] for x in ms])), 4)
                    for mk in ("rc_rmse_pp", "shape_rmse_pp", "f_crps_pp", "rul_mae", "glob_picp90", "loc_picp90", "loc_mpiw90_pp", "loc_noproxy_picp90")
                }
                for c in ms[0]["by_cohort"].keys()
            }
            entry["by_subset_mean"] = {
                sn: {
                    mk: round(float(np.nanmean([x["by_subset"][sn][mk] for x in ms])), 4)
                    for mk in ("n", "rc_rmse_pp", "shape_rmse_pp", "f_crps_pp", "e_score_pp", "rul_mae", "loc_jt_picp90", "loc_mpiw90_pp")
                }
                for sn in ms[0]["by_subset"].keys()
            }
            models_sum[mname] = entry

        # Clean non-duplicate m=7 unique comparator Holm family!
        c_ord_idx = cell_order_by_k[k_ev]
        boot_clusters = rep_group[c_ord_idx] if (use_groups and c_ord_idx is not None) else None
        pvals = {c: {} for c in unique_comps}
        for mk in cell_boot_keys:
            fl_v = np.mean(cell_metrics_by_k[k_ev]["FlowLife_CP"][mk], axis=0)
            raw_p = {}
            for comp in unique_comps:
                c_v = np.mean(cell_metrics_by_k[k_ev][comp][mk], axis=0)
                pr = paired_cluster_bootstrap_p(fl_v, c_v, cluster_ids=boot_clusters, n_boot=10000, seed=42)
                raw_p[comp] = pr
                pvals[comp][f"{mk}_gain_pct"] = round(100.0 * (float(np.mean(c_v)) - float(np.mean(fl_v))) / max(float(np.mean(c_v)), 1e-6), 2)
                pvals[comp][f"{mk}_p_raw"] = round(pr, 6)
            adj = holm_bonferroni(raw_p)
            for comp in unique_comps:
                pvals[comp][f"{mk}_p_holm"] = adj[comp]

        # Exact corrected 5x5 repeated-CV Nadeau-Bengio paired t-test (m=25, df=24, n_te/n_tr = 0.20/0.48)!
        for bk in block_boot_keys:
            fl_b = np.array(fold_block_by_k[k_ev]["FlowLife_CP"][bk], dtype=np.float64)
            raw_p = {}
            for comp in unique_comps:
                c_b = np.array(fold_block_by_k[k_ev][comp][bk], dtype=np.float64)
                pr = nadeau_bengio_corrected_t_p(fl_b - c_b, n_te_over_n_tr=NB_OVERLAP_RATIO)
                raw_p[comp] = pr
                pvals[comp][f"{bk}_gain_pct"] = round(100.0 * (float(np.nanmean(c_b)) - float(np.nanmean(fl_b))) / max(float(np.nanmean(c_b)), 1e-6), 2)
                pvals[comp][f"{bk}_nb_p_raw"] = round(pr, 6)
            adj = holm_bonferroni(raw_p)
            for comp in unique_comps:
                pvals[comp][f"{bk}_nb_p_holm"] = adj[comp]

        nat_sum = {}
        if native_pad_seed_recs[k_ev]:
            for nk in native_pad_seed_recs[k_ev][0].keys():
                nat_sum[nk] = round(float(np.mean([r[nk] for r in native_pad_seed_recs[k_ev]])), 4)

        out_by_k[f"K={k_ev}"] = {
            "models": models_sum,
            "paired_vs_flowlife": pvals,
            "bootstrap_mode": "cluster_replicate_group" if use_groups else "cell_level",
            "holm_family_size": len(unique_comps),
            "nb_n_folds": len(seeds) * N_OUTER_FOLDS,
            "nb_overlap_ratio": round(NB_OVERLAP_RATIO, 6),
            "flowbatt_padgrid_native_real_cycle_cp": nat_sum,
        }

    var_k_summary = {}
    if run_var_k_seeds:
        for k_ev in VAR_K_SCAN_LIST:
            var_k_summary[f"K={k_ev}"] = {}
            for mname in var_k_models:
                ms = var_k_seed_results[k_ev][mname]
                var_k_summary[f"K={k_ev}"][mname] = {
                    sk: round(float(np.nanmean([x[sk] for x in ms])), 4)
                    for sk in ("n_cells", "rc_rmse_pp", "shape_rmse_pp", "f_crps_pp", "e_score_pp", "rul_mae", "knee_mae", "glob_jt_picp90", "glob_mpiw90_pp", "loc_jt_picp90", "loc_mpiw90_pp", "loc_winkler90_pp", "loc_worst_cohort_picp90")
                }

    oof_packed = None
    if save_oof_seed is not None:
        oof_packed = {}
        for ok, plist in oof_store.items():
            if not plist:
                continue
            c_all = np.concatenate([x["cell_idx"] for x in plist])
            order = np.argsort(c_all)
            for field in plist[0].keys():
                oof_packed[f"{ok}__{field}"] = np.concatenate([x[field] for x in plist], axis=0)[order]

    return out_by_k, var_k_summary, oof_packed


def main() -> None:
    t0 = time.time()
    d = dict(np.load(CACHE_DIR / "flowlife_cache.npz", allow_pickle=True))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"=== FlowLife-CP V2 Camera-Ready Main 10-Model Suite: N={len(d['eol_cycle'])} cells ===")

    # 1. Primary: Label-Blind Exchangeable 5-Fold × 5 Independent Splits/Seeds + VarK Scan (3 seeds) + Seed-42 OOF dump
    res_exch, res_vark, oof_packed = run_benchmark_suite(
        d, split_key="fold_id", seeds=PAPER_SEEDS_5, use_groups=False,
        run_var_k_seeds=GROUP_SEEDS_3, save_oof_seed=42,
    )
    if oof_packed is not None:
        oof_p = RESULTS_DIR / "flowlife_paper_oof_seed42.npz"
        np.savez_compressed(oof_p, **oof_packed)
        print(f"[CHECKPOINT] Saved OOF real blind-test trajectories -> {oof_p} ({oof_p.stat().st_size/1024/1024:.2f} MB)")

    ckpt = {
        "idea_id": "idea007",
        "version": "v2_upgraded",
        "model": "FlowLife-CP V2 (Camera-Ready Main 10-Model Suite)",
        "device": str(DEVICE),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "amp_bf16": USE_BF16_AMP,
        "seeds_exchangeable": PAPER_SEEDS_5,
        "seeds_groupkfold": PAPER_SEEDS_5,
        "results_exchangeable_5fold_5seed": res_exch,
        "results_vark_scan_3seed": res_vark,
    }
    out_p = RESULTS_DIR / "flowlife_paper_main_results.json"
    out_p.write_text(json.dumps(_sanitize_json_obj(ckpt), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"[CHECKPOINT] Saved Exchangeable 5-seed + VarK scan -> {out_p} (elapsed {time.time()-t0:.1f}s)")

    # 2. Full Protocol/Replicate-Disjoint GroupKFold × 5 Independent Splits/Seeds!
    res_group, _, _ = run_benchmark_suite(
        d, split_key="fold_id_group", seeds=PAPER_SEEDS_5, use_groups=True,
        run_var_k_seeds=None, save_oof_seed=None,
    )
    ckpt["results_protocol_disjoint_groupkfold_5seed"] = res_group
    ckpt["total_elapsed_s"] = round(time.time() - t0, 1)
    ckpt["hw_telemetry"] = GLOBAL_HW_GUARD.summary_dict()
    out_p.write_text(json.dumps(_sanitize_json_obj(ckpt), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"\n[ALL DONE] Saved FULL V2 Main Results -> {out_p} (elapsed {ckpt['total_elapsed_s']}s)")
    print("HW Telemetry:", ckpt["hw_telemetry"])


if __name__ == "__main__":
    main()
