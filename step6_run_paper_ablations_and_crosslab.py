"""Step 6: Camera-Ready V2 Unified 5-Seed Ablations, ODE vs. v-Pred DDIM Pareto,
Complete 4-Laboratory Leave-One-Laboratory-Out (LOLO) Transfer & Multi-Seed XAI for idea007 (FlowLife-CP V2).

100% Pure Data-Driven (ZERO physics/electrochemistry), ZERO leakage, single RTX 4070 (< 2.5 GB VRAM):
  Part A: UNIFIED 10-Variant Single-Reference Component & Representation Ablation (5 independent splits/seeds
          [42, 123, 777, 2024, 3407]) on BOTH Exchangeable 5-Fold CV & Full Protocol-Disjoint GroupKFold!
          ZERO Ref A vs. Ref B split! Per-(seed, fold) matched RNG, ONE shared Holm family (m=9), cluster-level
          bootstrap on GroupKFold, corrected 5x5 Nadeau-Bengio t-test, AND unconfounded `PostHoc_Isotonic_FlowLife`!
  Part B: Generative Step-Count Efficiency Pareto (FlowLife Heun n in {2,4,8,12,24} vs fixed v-pred DDIM
          n in {10,25,50,100}, 3 seeds [42, 2024, 3407]).
  Part C: COMPLETE 4-Laboratory Leave-One-Laboratory-Out (LOLO) Transfer (-> SNL, -> Tongji, -> SDU, -> MATR,
          3 seeds [42, 2024, 3407] at K=50, 100): Zero-Shot Source Calibration vs. 12-Cell Target Recalibration
          (ZERO retraining!) under BOTH replicate-disjoint AND exchangeable target splits, plus SNL Temp/Chem breakdown!
  Part D: Multi-Seed Pure Data-Driven Early-Telemetry XAI (3 seeds [42, 2024, 3407], explicit group cardinalities
          (n_tab, n_seq), joint 6-group permutation importance + causal VarK-Encoder per-cycle attention profiles!).
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

warnings.filterwarnings("ignore")

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, str(CODE_DIR / "src"))
from hw_guard import GLOBAL_HW_GUARD  # noqa: E402  # MUST be imported BEFORE numpy/torch!

import numpy as np  # noqa: E402
import torch  # noqa: E402

from flowlife_config import (  # noqa: E402
    CACHE_DIR,
    COHORTS,
    CONFORMAL_ALPHA,
    EOL_THRESH,
    K_EVAL_LIST,
    N_OUTER_FOLDS,
    RESULTS_DIR,
    SHAPE_M,
)
from flowlife_models import (  # noqa: E402
    BiGRUSeq2Traj,
    ConditionalFlowForecaster,
    DDIMDiffusionForecaster,
    FIXED_GRID_MAX_H,
    FixedGridFlowBattForecaster,
    PatchTransformerForecaster,
    count_parameters,
    extract_mono_clr_np,
    project_monotone_nonincreasing_np,
)
from functional_cp import (  # noqa: E402
    crps_ensemble_1d,
    evaluate_functional_conformal,
    evaluate_rul_conformal,
    fit_symmetric_loc_kernel,
    nadeau_bengio_corrected_t_p,
    paired_cluster_bootstrap_p,
)
from step5_run_paper_main_5seed import (  # noqa: E402
    DEVICE,
    FairLGBMDirectModel,
    GROUP_SEEDS_3,
    NB_OVERLAP_RATIO,
    PAPER_SEEDS_5,
    TRAIN_K_GRID,
    VAR_K_SCAN_LIST,
    _apply_posthoc_ensemble_scale,
    _apply_scalers,
    _build_multi_k_dataset,
    _calibrate_posthoc_ensemble_on_es,
    _calibrate_posthoc_gaussian_on_es,
    _fit_feature_scalers,
    _predict_deterministic_torch,
    _sample_generative_torch,
    _sanitize_json_obj,
    _split_fold_4way,
    _summarize_model_eval,
    _train_deterministic_torch,
    _train_generative_torch,
    holm_bonferroni,
    set_seed,
)


def _extract_soh_pad_grid_m(SOH_full: np.ndarray, cell_idx: np.ndarray, k_arr: np.ndarray, grid_m: int) -> np.ndarray:
    """Extract fixed real-cycle padded SOH target on an arbitrary grid resolution `grid_m` over (0, FIXED_GRID_MAX_H]."""
    N = len(cell_idx)
    h_grid = np.linspace(FIXED_GRID_MAX_H / grid_m, FIXED_GRID_MAX_H, grid_m, dtype=np.float64)
    out = np.zeros((N, grid_m), dtype=np.float32)
    for i in range(N):
        row = SOH_full[cell_idx[i]]
        n_v = int(np.sum(np.isfinite(row)))
        c_idx = np.arange(n_v, dtype=np.float64)
        c_pad = float(k_arr[i] - 1) + h_grid
        soh_p = np.interp(c_pad, c_idx, row[:n_v].astype(np.float64), right=EOL_THRESH)
        out[i] = np.clip(soh_p, 0.75, 1.25).astype(np.float32)
    return out


def _pool_fold_evals(flist: List[Dict], cohort_id: np.ndarray) -> Tuple[Dict, Dict[str, np.ndarray], np.ndarray]:
    c_all = np.concatenate([x["cell_idx"] for x in flist])
    order = np.argsort(c_all)
    c_ord_idx = c_all[order]
    keys = (
        "rc_rmse_pp", "rc_eol_rmse_pp", "shape_rmse_pp", "eol_bd_err_pp", "f_crps_pp", "e_score_pp",
        "rul_ae", "rul_ape", "rul_crps", "rul_glob_cov", "rul_glob_w", "rul_loc_cov", "rul_loc_w",
        "knee_ae", "knee_crps", "mono_strict", "mono_jagged", "tv_rough_pp",
        "glob_cov", "glob_mpiw_pp", "glob_wink_pp", "loc_cov", "loc_mpiw_pp", "loc_wink_pp", "marg_cov",
    )
    arrs = {ka: np.concatenate([x[ka] for x in flist])[order] for ka in keys}

    def _fm(a: np.ndarray) -> float:
        f = a[np.isfinite(a)]
        return float(np.mean(f)) if len(f) > 0 else float("nan")

    c_ord = cohort_id[c_ord_idx]
    snl_m = c_ord == 3
    g_covs, l_covs = [], []
    by_coh = {}
    for ci in range(len(COHORTS)):
        mc = c_ord == ci
        if np.any(mc):
            gc_i = float(np.mean(arrs["glob_cov"][mc]))
            lc_i = float(np.mean(arrs["loc_cov"][mc]))
            g_covs.append(gc_i); l_covs.append(lc_i)
            by_coh[COHORTS[ci]] = {
                "shape_rmse_pp": round(float(np.mean(arrs["shape_rmse_pp"][mc])), 4),
                "f_crps_pp": round(float(np.mean(arrs["f_crps_pp"][mc])), 4),
                "loc_picp90": round(lc_i, 4),
            }

    rec = {
        "n_cells": int(len(c_all)),
        "rc_rmse_pp": round(float(np.mean(arrs["rc_rmse_pp"])), 4),
        "rc_eol_rmse_pp": round(float(np.mean(arrs["rc_eol_rmse_pp"])), 4),
        "shape_rmse_pp": round(float(np.mean(arrs["shape_rmse_pp"])), 4),
        "eol_bd_err_pp": round(float(np.mean(arrs["eol_bd_err_pp"])), 4),
        "f_crps_pp": round(float(np.mean(arrs["f_crps_pp"])), 4),
        "e_score_pp": round(float(np.mean(arrs["e_score_pp"])), 4),
        "rul_mae": round(float(np.mean(arrs["rul_ae"])), 2),
        "rul_mape_pct": round(float(np.mean(arrs["rul_ape"])), 2),
        "rul_crps": round(float(np.mean(arrs["rul_crps"])), 2),
        "knee_mae": round(float(np.mean(arrs["knee_ae"])), 2),
        "knee_crps": round(float(np.mean(arrs["knee_crps"])), 2),
        "glob_jt_picp90": round(float(np.mean(arrs["glob_cov"])), 4),
        "glob_mpiw90_pp": round(_fm(arrs["glob_mpiw_pp"]), 4),
        "glob_winkler90_pp": round(_fm(arrs["glob_wink_pp"]), 4),
        "loc_jt_picp90": round(float(np.mean(arrs["loc_cov"])), 4),
        "loc_mpiw90_pp": round(_fm(arrs["loc_mpiw_pp"]), 4),
        "loc_winkler90_pp": round(_fm(arrs["loc_wink_pp"]), 4),
        "loc_inf_rate_pct": round(100.0 * float(np.mean(~np.isfinite(arrs["loc_mpiw_pp"]))), 3),
        "loc_worst_cohort_picp90": round(min(l_covs), 4),
        "snl_shape_rmse_pp": round(float(np.mean(arrs["shape_rmse_pp"][snl_m])), 4) if np.any(snl_m) else 0.0,
        "snl_f_crps_pp": round(float(np.mean(arrs["f_crps_pp"][snl_m])), 4) if np.any(snl_m) else 0.0,
        "snl_loc_picp90": round(float(np.mean(arrs["loc_cov"][snl_m])), 4) if np.any(snl_m) else 0.0,
        "mono_strict_pct": round(100.0 * float(np.mean(arrs["mono_strict"])), 2),
        "mono_jagged_pct": round(100.0 * float(np.mean(arrs["mono_jagged"])), 2),
        "tv_rough_pp": round(float(np.mean(arrs["tv_rough_pp"])), 3),
        "by_cohort": by_coh,
    }
    return rec, arrs, c_ord_idx


# ==============================================================================
# PART A: UNIFIED 10-Variant Single-Reference 5-Seed Ablation Suite (ZERO Ref A/B split!)
# ==============================================================================
def run_part_a_ablations(d: Dict[str, np.ndarray], seeds: List[int]) -> Dict:
    X_early, QV_early, SOH_full = d["X_early"], d["QV_early"], d["SOH_full"]
    eol_cycle, knee_cycle, cohort_id, q_init = d["eol_cycle"], d["knee_cycle"], d["cohort_id"], d["q_init"]
    rep_group = d["replicate_group"]

    variant_names = [
        "FlowLife_CP_Full",
        "wo_Sobolev_H1",
        "wo_C1_GP_Prior",
        "wo_GP_and_Sobolev",
        "wo_Logit_Normal",
        "wo_Dirichlet_Pinning",
        "wo_VarK_FixedK100",
        "PostHoc_Isotonic_FlowLife",
        "Hard_Mono_Simplex_CLR",
        "FlowBatt_PadGrid_M128",
    ]
    out_regimes = {}
    for reg_name, split_key, use_groups in [
        ("exchangeable_5fold_5seed", "fold_id", False),
        ("protocol_disjoint_groupkfold_5seed", "fold_id_group", True),
    ]:
        multi_key = f"{split_key}_multi"
        fold_id_multi = d[multi_key] if multi_key in d else np.repeat(d[split_key][None, :], len(seeds), axis=0)
        group_ids = rep_group if use_groups else None

        seed_recs = {k: {v: [] for v in variant_names} for k in K_EVAL_LIST}
        cell_keys = ("rc_rmse_pp", "rc_eol_rmse_pp", "shape_rmse_pp", "f_crps_pp", "e_score_pp", "rul_ae", "knee_ae", "tv_rough_pp")
        cell_arrs = {k: {v: {ck: [] for ck in cell_keys} for v in variant_names} for k in K_EVAL_LIST}
        cell_order_by_k: Dict[int, Optional[np.ndarray]] = {k: None for k in K_EVAL_LIST}
        fold_w_blocks = {k: {v: [] for v in variant_names} for k in K_EVAL_LIST}
        wo_vark_scan = {k: [] for k in VAR_K_SCAN_LIST}
        full_vark_scan = {k: [] for k in VAR_K_SCAN_LIST}
        param_counts: Dict[str, int] = {}

        for s_idx, seed in enumerate(seeds):
            fold_id = fold_id_multi[s_idx % len(fold_id_multi)]
            print(f"\n=== [Part A Unified Ablation | {reg_name} | Seed {seed} (split#{s_idx})] ===")
            f_col = {k: {v: [] for v in variant_names} for k in K_EVAL_LIST}
            f_vark_wo = {k: [] for k in VAR_K_SCAN_LIST}
            f_vark_full = {k: [] for k in VAR_K_SCAN_LIST}

            for fold in range(N_OUTER_FOLDS):
                t_f0 = time.time()
                tr_idx, es_idx, cal_idx, te_idx = _split_fold_4way(
                    fold_id, cohort_id, test_fold=fold, group_ids=group_ids, rng_salt=s_idx
                )
                ds_tr = _build_multi_k_dataset(tr_idx, X_early, QV_early, SOH_full, eol_cycle, q_init, TRAIN_K_GRID, is_eval=False)
                ds_es = _build_multi_k_dataset(es_idx, X_early, QV_early, SOH_full, eol_cycle, q_init, K_EVAL_LIST, is_eval=False)
                sc = _fit_feature_scalers(ds_tr["seq_x"], ds_tr["seq_m"], ds_tr["tab_x"])
                tr_sx, tr_tx = _apply_scalers(ds_tr["seq_x"], ds_tr["seq_m"], ds_tr["tab_x"], sc)
                es_sx, es_tx = _apply_scalers(ds_es["seq_x"], ds_es["seq_m"], ds_es["tab_x"], sc)

                ds_tr100 = _build_multi_k_dataset(tr_idx, X_early, QV_early, SOH_full, eol_cycle, q_init, [100], is_eval=False)
                ds_es100 = _build_multi_k_dataset(es_idx, X_early, QV_early, SOH_full, eol_cycle, q_init, [100], is_eval=False)
                sc100 = _fit_feature_scalers(ds_tr100["seq_x"], ds_tr100["seq_m"], ds_tr100["tab_x"])
                tr100_sx, tr100_tx = _apply_scalers(ds_tr100["seq_x"], ds_tr100["seq_m"], ds_tr100["tab_x"], sc100)
                es100_sx, es100_tx = _apply_scalers(ds_es100["seq_x"], ds_es100["seq_m"], ds_es100["tab_x"], sc100)

                tr_y_sob = np.concatenate([ds_tr["log_rul"][:, None], ds_tr["g_int"]], axis=-1)
                tr_y_raw = np.concatenate([ds_tr["log_rul"][:, None], ds_tr["g_true"]], axis=-1)
                tr_y_clr = np.concatenate([ds_tr["log_rul"][:, None], extract_mono_clr_np(ds_tr["g_true"])], axis=-1)
                tr_y_100 = np.concatenate([ds_tr100["log_rul"][:, None], ds_tr100["g_int"]], axis=-1)
                tr_pad_128 = _extract_soh_pad_grid_m(SOH_full, ds_tr["cell_idx"], ds_tr["K"], grid_m=128)
                es_pad_128 = _extract_soh_pad_grid_m(SOH_full, ds_es["cell_idx"], ds_es["K"], grid_m=128)

                k_list_use = VAR_K_SCAN_LIST if (reg_name == "exchangeable_5fold_5seed" and seed in GROUP_SEEDS_3) else K_EVAL_LIST
                eval_packs = {}
                eval_packs_100 = {}
                for k_ev in k_list_use:
                    ds_tr_k = _build_multi_k_dataset(tr_idx, X_early, QV_early, SOH_full, eol_cycle, q_init, [k_ev], is_eval=False)
                    ds_ca = _build_multi_k_dataset(cal_idx, X_early, QV_early, SOH_full, eol_cycle, q_init, [k_ev], is_eval=True)
                    ds_te = _build_multi_k_dataset(te_idx, X_early, QV_early, SOH_full, eol_cycle, q_init, [k_ev], is_eval=True)
                    _, tk_tx = _apply_scalers(ds_tr_k["seq_x"], ds_tr_k["seq_m"], ds_tr_k["tab_x"], sc)
                    ca_sx, ca_tx = _apply_scalers(ds_ca["seq_x"], ds_ca["seq_m"], ds_ca["tab_x"], sc)
                    te_sx, te_tx = _apply_scalers(ds_te["seq_x"], ds_te["seq_m"], ds_te["tab_x"], sc)
                    kern = fit_symmetric_loc_kernel(tk_tx, n_components=6, k_nn_frac=0.06, eta_floor=0.02)
                    eval_packs[k_ev] = (ds_ca, ca_sx, ca_tx, ds_te, te_sx, te_tx, kern.kernel_matrix(te_tx, ca_tx), kern.kernel_matrix(ca_tx, ca_tx))

                    ca100_sx, ca100_tx = _apply_scalers(ds_ca["seq_x"], ds_ca["seq_m"], ds_ca["tab_x"], sc100)
                    te100_sx, te100_tx = _apply_scalers(ds_te["seq_x"], ds_te["seq_m"], ds_te["tab_x"], sc100)
                    eval_packs_100[k_ev] = (ds_ca, ca100_sx, ca100_tx, ds_te, te100_sx, te100_tx, eval_packs[k_ev][6], eval_packs[k_ev][7])

                specs = [
                    ("FlowLife_CP_Full", lambda: ConditionalFlowForecaster(mode="sobolev_gp"), "flow", tr_sx, ds_tr["seq_m"], tr_tx, tr_y_sob, es_sx, ds_es["seq_m"], es_tx, ds_es, None, eval_packs),
                    ("wo_Sobolev_H1", lambda: ConditionalFlowForecaster(mode="sobolev_gp", lambda_h1=0.0), "flow", tr_sx, ds_tr["seq_m"], tr_tx, tr_y_sob, es_sx, ds_es["seq_m"], es_tx, ds_es, None, eval_packs),
                    ("wo_C1_GP_Prior", lambda: ConditionalFlowForecaster(mode="sobolev_gp", use_c1_gp=False), "flow", tr_sx, ds_tr["seq_m"], tr_tx, tr_y_sob, es_sx, ds_es["seq_m"], es_tx, ds_es, None, eval_packs),
                    ("wo_GP_and_Sobolev", lambda: ConditionalFlowForecaster(mode="sobolev_gp", use_c1_gp=False, lambda_h1=0.0), "flow", tr_sx, ds_tr["seq_m"], tr_tx, tr_y_sob, es_sx, ds_es["seq_m"], es_tx, ds_es, None, eval_packs),
                    ("wo_Logit_Normal", lambda: ConditionalFlowForecaster(mode="sobolev_gp", use_logit_normal=False), "flow", tr_sx, ds_tr["seq_m"], tr_tx, tr_y_sob, es_sx, ds_es["seq_m"], es_tx, ds_es, None, eval_packs),
                    ("wo_Dirichlet_Pinning", lambda: ConditionalFlowForecaster(mode="sobolev_gp", use_pinning=False), "flow", tr_sx, ds_tr["seq_m"], tr_tx, tr_y_raw, es_sx, ds_es["seq_m"], es_tx, ds_es, None, eval_packs),
                    ("wo_VarK_FixedK100", lambda: ConditionalFlowForecaster(mode="sobolev_gp"), "flow", tr100_sx, ds_tr100["seq_m"], tr100_tx, tr_y_100, es100_sx, ds_es100["seq_m"], es100_tx, ds_es100, None, eval_packs_100),
                    ("Hard_Mono_Simplex_CLR", lambda: ConditionalFlowForecaster(mode="mono_simplex", use_logit_normal=True), "flow", tr_sx, ds_tr["seq_m"], tr_tx, tr_y_clr, es_sx, ds_es["seq_m"], es_tx, ds_es, None, eval_packs),
                    ("FlowBatt_PadGrid_M128", lambda: FixedGridFlowBattForecaster(grid_m=128, d_hid=160), "fixed_grid", tr_sx, ds_tr["seq_m"], tr_tx, tr_pad_128, es_sx, ds_es["seq_m"], es_tx, ds_es, es_pad_128, eval_packs),
                ]

                for vname, net_fn, kind, tsx, tsm, ttx, ty, esx, esm, etx, d_es, es_pad_u, epks in specs:
                    # Matched per-(seed, fold) RNG seed BEFORE every variant (eliminates initialization ordering drift!)
                    set_seed(seed * 10000 + fold * 100)
                    net = net_fn()
                    param_counts[vname] = count_parameters(net)
                    if vname == "FlowLife_CP_Full":
                        param_counts["PostHoc_Isotonic_FlowLife"] = param_counts[vname]

                    bs_u = 32 if vname == "wo_VarK_FixedK100" else 192
                    ep_u = 200 if vname == "wo_VarK_FixedK100" else 140
                    net, ymu, ysd, _ = _train_generative_torch(
                        net, kind, tsx, tsm, ttx, ty, esx, esm, etx, d_es["log_rul"], d_es["g_true"],
                        es_soh_pad=es_pad_u, max_epochs=ep_u, batch_size=bs_u,
                    )
                    es_rs, es_gs, _ = _sample_generative_torch(
                        net, kind, esx, esm, etx, ymu, ysd, 64, 12, seed * 100 + fold, soh_k=d_es["soh_k"]
                    )
                    gr, gg = _calibrate_posthoc_ensemble_on_es(d_es["log_rul"], d_es["g_true"], es_rs, es_gs)

                    for k_ev, (ds_ca, ca_sx, ca_tx, ds_te, te_sx, te_tx, w_tc, w_cc) in epks.items():
                        need_vark = (reg_name == "exchangeable_5fold_5seed" and seed in GROUP_SEEDS_3) and vname in ("FlowLife_CP_Full", "wo_VarK_FixedK100")
                        if k_ev not in K_EVAL_LIST and not need_vark:
                            continue
                        c_rs0, c_gs0, _ = _sample_generative_torch(
                            net, kind, ca_sx, ds_ca["seq_m"], ca_tx, ymu, ysd, 64, 12, seed * 100 + fold * 10 + k_ev, soh_k=ds_ca["soh_k"]
                        )
                        t_rs0, t_gs0, _ = _sample_generative_torch(
                            net, kind, te_sx, ds_te["seq_m"], te_tx, ymu, ysd, 64, 12, seed * 100 + fold * 10 + k_ev + 1, soh_k=ds_te["soh_k"]
                        )
                        c_rs, c_gs = _apply_posthoc_ensemble_scale(c_rs0, c_gs0, gr, gg)
                        t_rs, t_gs = _apply_posthoc_ensemble_scale(t_rs0, t_gs0, gr, gg)
                        res_ev = _summarize_model_eval(
                            SOH_full, eol_cycle, knee_cycle, k_ev, ds_te["cell_idx"], ds_te["soh_obs_seq"],
                            ds_ca["soh_k"], ds_ca["log_rul"], ds_ca["g_true"], ds_te["soh_k"], ds_te["log_rul"], ds_te["g_true"],
                            np.median(np.log(c_rs), axis=1), np.clip(np.std(np.log(c_rs), axis=1), 0.04, 2.0),
                            np.median(c_gs, axis=1), np.clip(np.std(c_gs, axis=1), 0.015, 1.0),
                            np.median(np.log(t_rs), axis=1), np.clip(np.std(np.log(t_rs), axis=1), 0.04, 2.0),
                            np.median(t_gs, axis=1), np.clip(np.std(t_gs, axis=1), 0.015, 1.0),
                            w_tc, w_cc, rng_seed=0, te_rul_samples=t_rs, te_g_samples=t_gs, mc_raw_only=False,
                        )
                        if k_ev in K_EVAL_LIST:
                            f_col[k_ev][vname].append(res_ev)
                            fin_w = res_ev["loc_mpiw_pp"][np.isfinite(res_ev["loc_mpiw_pp"])]
                            fold_w_blocks[k_ev][vname].append(float(np.mean(fin_w)) if len(fin_w) > 0 else float("nan"))
                        if need_vark:
                            if vname == "wo_VarK_FixedK100":
                                f_vark_wo[k_ev].append(res_ev)
                            else:
                                f_vark_full[k_ev].append(res_ev)

                        # UNCONFOUNDED PostHoc_Isotonic_FlowLife: EXACT same trained C1-GP + Sobolev-H1 samples projected via PAVA!
                        if vname == "FlowLife_CP_Full" and k_ev in K_EVAL_LIST:
                            c_gs_iso = project_monotone_nonincreasing_np(c_gs)
                            t_gs_iso = project_monotone_nonincreasing_np(t_gs)
                            res_iso = _summarize_model_eval(
                                SOH_full, eol_cycle, knee_cycle, k_ev, ds_te["cell_idx"], ds_te["soh_obs_seq"],
                                ds_ca["soh_k"], ds_ca["log_rul"], ds_ca["g_true"], ds_te["soh_k"], ds_te["log_rul"], ds_te["g_true"],
                                np.median(np.log(c_rs), axis=1), np.clip(np.std(np.log(c_rs), axis=1), 0.04, 2.0),
                                np.median(c_gs_iso, axis=1), np.clip(np.std(c_gs_iso, axis=1), 0.015, 1.0),
                                np.median(np.log(t_rs), axis=1), np.clip(np.std(np.log(t_rs), axis=1), 0.04, 2.0),
                                np.median(t_gs_iso, axis=1), np.clip(np.std(t_gs_iso, axis=1), 0.015, 1.0),
                                w_tc, w_cc, rng_seed=0, te_rul_samples=t_rs, te_g_samples=t_gs_iso, mc_raw_only=False,
                            )
                            f_col[k_ev]["PostHoc_Isotonic_FlowLife"].append(res_iso)
                            fin_wi = res_iso["loc_mpiw_pp"][np.isfinite(res_iso["loc_mpiw_pp"])]
                            fold_w_blocks[k_ev]["PostHoc_Isotonic_FlowLife"].append(float(np.mean(fin_wi)) if len(fin_wi) > 0 else float("nan"))

                GLOBAL_HW_GUARD.check(f"partA_{reg_name}_s{seed}_f{fold}")
                print(f"    [PartA {reg_name} s={seed} fold={fold+1}/{N_OUTER_FOLDS}] completed in {time.time()-t_f0:.1f}s", flush=True)

            for k_ev in K_EVAL_LIST:
                print(f"  [{reg_name} | Seed {seed} | K={k_ev}]")
                for vname in variant_names:
                    rec, arrs, c_ord_idx = _pool_fold_evals(f_col[k_ev][vname], cohort_id)
                    if cell_order_by_k[k_ev] is None:
                        cell_order_by_k[k_ev] = c_ord_idx
                    seed_recs[k_ev][vname].append(rec)
                    for ck in cell_keys:
                        cell_arrs[k_ev][vname][ck].append(arrs[ck])
                    print(
                        f"    {vname:26s} | Sh={rec['shape_rmse_pp']:.3f} | BD={rec['eol_bd_err_pp']:.3f} | "
                        f"F-CRPS={rec['f_crps_pp']:.3f} | RUL={rec['rul_mae']:5.1f} | "
                        f"SNL_Sh={rec['snl_shape_rmse_pp']:.3f} | Rough={rec['tv_rough_pp']:4.2f} | L_W={rec['loc_mpiw90_pp']:4.2f}"
                    )
            if reg_name == "exchangeable_5fold_5seed" and seed in GROUP_SEEDS_3:
                for k_ev in VAR_K_SCAN_LIST:
                    wo_vark_scan[k_ev].append(_pool_fold_evals(f_vark_wo[k_ev], cohort_id)[0])
                    full_vark_scan[k_ev].append(_pool_fold_evals(f_vark_full[k_ev], cohort_id)[0])

        # Aggregate across all 5 seeds + ONE unified Holm family (m=9) vs FlowLife_CP_Full!
        reg_out = {}
        sc_keys = [k for k in seed_recs[K_EVAL_LIST[0]]["FlowLife_CP_Full"][0].keys() if k not in ("n_cells", "by_cohort")]
        for k_ev in K_EVAL_LIST:
            v_sum = {}
            for vname in variant_names:
                ms = seed_recs[k_ev][vname]
                ent = {"params": param_counts[vname], "n_cells": ms[0]["n_cells"]}
                for sk in sc_keys:
                    vals = [x[sk] for x in ms if x[sk] is not None and np.isfinite(x[sk])]
                    ent[f"{sk}_mean"] = round(float(np.mean(vals)), 4) if vals else None
                    ent[f"{sk}_std"] = round(float(np.std(vals, ddof=1 if len(vals) > 1 else 0)), 4) if vals else None
                ent["by_cohort_mean"] = {
                    c: {
                        mk: round(float(np.mean([x["by_cohort"][c][mk] for x in ms])), 4)
                        for mk in ("shape_rmse_pp", "f_crps_pp", "loc_picp90")
                    }
                    for c in ms[0]["by_cohort"].keys()
                }
                v_sum[vname] = ent

            comps = [v for v in variant_names if v != "FlowLife_CP_Full"]
            c_ord_idx = cell_order_by_k[k_ev]
            boot_clusters = rep_group[c_ord_idx] if (use_groups and c_ord_idx is not None) else None
            pvals = {c: {} for c in comps}
            for ck in cell_keys:
                fl_v = np.mean(cell_arrs[k_ev]["FlowLife_CP_Full"][ck], axis=0)
                raw_p = {}
                for c in comps:
                    cv = np.mean(cell_arrs[k_ev][c][ck], axis=0)
                    pr = paired_cluster_bootstrap_p(fl_v, cv, cluster_ids=boot_clusters, n_boot=10000, seed=42)
                    raw_p[c] = pr
                    pvals[c][f"{ck}_gain_pct"] = round(100.0 * (float(np.mean(cv)) - float(np.mean(fl_v))) / max(float(np.mean(cv)), 1e-6), 2)
                    pvals[c][f"{ck}_p_raw"] = round(pr, 6)
                adj = holm_bonferroni(raw_p)
                for c in comps:
                    pvals[c][f"{ck}_p_holm"] = adj[c]

            fl_b = np.array(fold_w_blocks[k_ev]["FlowLife_CP_Full"], dtype=np.float64)
            raw_w = {}
            for c in comps:
                c_b = np.array(fold_w_blocks[k_ev][c], dtype=np.float64)
                pr = nadeau_bengio_corrected_t_p(fl_b - c_b, n_te_over_n_tr=NB_OVERLAP_RATIO)
                raw_w[c] = pr
                pvals[c]["loc_mpiw90_gain_pct"] = round(100.0 * (float(np.nanmean(c_b)) - float(np.nanmean(fl_b))) / max(float(np.nanmean(c_b)), 1e-6), 2)
                pvals[c]["loc_mpiw90_nb_p_raw"] = round(pr, 6)
            adj_w = holm_bonferroni(raw_w)
            for c in comps:
                pvals[c]["loc_mpiw90_nb_p_holm"] = adj_w[c]

            reg_out[f"K={k_ev}"] = {
                "variants": v_sum,
                "paired_vs_full": pvals,
                "holm_family_size": len(comps),
                "bootstrap_mode": "cluster_replicate_group" if use_groups else "cell_level",
            }

        if reg_name == "exchangeable_5fold_5seed":
            reg_out["vark_vs_fixedk100_scan"] = {
                f"K={k_ev}": {
                    "FlowLife_CP_Full": {sk: round(float(np.mean([x[sk] for x in full_vark_scan[k_ev]])), 4) for sk in ("rc_rmse_pp", "shape_rmse_pp", "f_crps_pp", "rul_mae", "loc_jt_picp90", "loc_mpiw90_pp")},
                    "wo_VarK_FixedK100": {sk: round(float(np.mean([x[sk] for x in wo_vark_scan[k_ev]])), 4) for sk in ("rc_rmse_pp", "shape_rmse_pp", "f_crps_pp", "rul_mae", "loc_jt_picp90", "loc_mpiw90_pp")},
                }
                for k_ev in VAR_K_SCAN_LIST
            }
        out_regimes[reg_name] = reg_out
    return out_regimes


# ==============================================================================
# PART B: ODE vs. Fixed v-Prediction DDIM Step-Count Efficiency Pareto (3 Seeds)
# ==============================================================================
def run_part_b_ode_pareto(d: Dict[str, np.ndarray], seeds: List[int]) -> Dict:
    X_early, QV_early, SOH_full = d["X_early"], d["QV_early"], d["SOH_full"]
    eol_cycle, knee_cycle, cohort_id, q_init = d["eol_cycle"], d["knee_cycle"], d["cohort_id"], d["q_init"]
    fold_id_multi = d["fold_id_multi"] if "fold_id_multi" in d else np.repeat(d["fold_id"][None, :], len(seeds), axis=0)

    flow_steps = [2, 4, 8, 12, 24]
    ddim_steps = [10, 25, 50, 100]
    k_ev = 100
    recs = {"FlowLife_Heun": {st: [] for st in flow_steps}, "DDIM_Diffusion": {st: [] for st in ddim_steps}}
    ms_lat = {"FlowLife_Heun": {st: [] for st in flow_steps}, "DDIM_Diffusion": {st: [] for st in ddim_steps}}

    for s_idx, seed in enumerate(seeds):
        fold_id = fold_id_multi[s_idx % len(fold_id_multi)]
        print(f"\n=== [Part B ODE/v-Pred DDIM Pareto | Seed {seed} | K={k_ev}] ===")
        f_fl = {st: [] for st in flow_steps}
        f_dd = {st: [] for st in ddim_steps}
        for fold in range(N_OUTER_FOLDS):
            tr_idx, es_idx, cal_idx, te_idx = _split_fold_4way(fold_id, cohort_id, test_fold=fold, rng_salt=s_idx)
            ds_tr = _build_multi_k_dataset(tr_idx, X_early, QV_early, SOH_full, eol_cycle, q_init, TRAIN_K_GRID, is_eval=False)
            ds_es = _build_multi_k_dataset(es_idx, X_early, QV_early, SOH_full, eol_cycle, q_init, K_EVAL_LIST, is_eval=False)
            ds_tr_k = _build_multi_k_dataset(tr_idx, X_early, QV_early, SOH_full, eol_cycle, q_init, [k_ev], is_eval=False)
            ds_ca = _build_multi_k_dataset(cal_idx, X_early, QV_early, SOH_full, eol_cycle, q_init, [k_ev], is_eval=True)
            ds_te = _build_multi_k_dataset(te_idx, X_early, QV_early, SOH_full, eol_cycle, q_init, [k_ev], is_eval=True)
            sc = _fit_feature_scalers(ds_tr["seq_x"], ds_tr["seq_m"], ds_tr["tab_x"])
            tr_sx, tr_tx = _apply_scalers(ds_tr["seq_x"], ds_tr["seq_m"], ds_tr["tab_x"], sc)
            es_sx, es_tx = _apply_scalers(ds_es["seq_x"], ds_es["seq_m"], ds_es["tab_x"], sc)
            _, tk_tx = _apply_scalers(ds_tr_k["seq_x"], ds_tr_k["seq_m"], ds_tr_k["tab_x"], sc)
            ca_sx, ca_tx = _apply_scalers(ds_ca["seq_x"], ds_ca["seq_m"], ds_ca["tab_x"], sc)
            te_sx, te_tx = _apply_scalers(ds_te["seq_x"], ds_te["seq_m"], ds_te["tab_x"], sc)
            kern = fit_symmetric_loc_kernel(tk_tx, n_components=6, k_nn_frac=0.06, eta_floor=0.02)
            w_tc, w_cc = kern.kernel_matrix(te_tx, ca_tx), kern.kernel_matrix(ca_tx, ca_tx)
            tr_y_pin = np.concatenate([ds_tr["log_rul"][:, None], ds_tr["g_int"]], axis=-1)

            set_seed(seed * 10000 + fold * 100)
            fl_net, fl_mu, fl_sd, _ = _train_generative_torch(
                ConditionalFlowForecaster(mode="sobolev_gp"), "flow",
                tr_sx, ds_tr["seq_m"], tr_tx, tr_y_pin,
                es_sx, ds_es["seq_m"], es_tx, ds_es["log_rul"], ds_es["g_true"],
            )
            _sample_generative_torch(fl_net, "flow", te_sx[:8], ds_te["seq_m"][:8], te_tx[:8], fl_mu, fl_sd, 64, 4, 0)
            for st in flow_steps:
                es_rs, es_gs, _ = _sample_generative_torch(fl_net, "flow", es_sx, ds_es["seq_m"], es_tx, fl_mu, fl_sd, 64, st, seed * 100 + fold)
                gr, gg = _calibrate_posthoc_ensemble_on_es(ds_es["log_rul"], ds_es["g_true"], es_rs, es_gs)
                c_rs0, c_gs0, _ = _sample_generative_torch(fl_net, "flow", ca_sx, ds_ca["seq_m"], ca_tx, fl_mu, fl_sd, 64, st, seed * 100 + fold * 10 + 1)
                t_rs0, t_gs0, ms_c = _sample_generative_torch(fl_net, "flow", te_sx, ds_te["seq_m"], te_tx, fl_mu, fl_sd, 64, st, seed * 100 + fold * 10 + 2)
                ms_lat["FlowLife_Heun"][st].append(ms_c)
                c_rs, c_gs = _apply_posthoc_ensemble_scale(c_rs0, c_gs0, gr, gg)
                t_rs, t_gs = _apply_posthoc_ensemble_scale(t_rs0, t_gs0, gr, gg)
                f_fl[st].append(
                    _summarize_model_eval(
                        SOH_full, eol_cycle, knee_cycle, k_ev, ds_te["cell_idx"], ds_te["soh_obs_seq"],
                        ds_ca["soh_k"], ds_ca["log_rul"], ds_ca["g_true"], ds_te["soh_k"], ds_te["log_rul"], ds_te["g_true"],
                        np.median(np.log(c_rs), axis=1), np.clip(np.std(np.log(c_rs), axis=1), 0.04, 2.0),
                        np.median(c_gs, axis=1), np.clip(np.std(c_gs, axis=1), 0.015, 1.0),
                        np.median(np.log(t_rs), axis=1), np.clip(np.std(np.log(t_rs), axis=1), 0.04, 2.0),
                        np.median(t_gs, axis=1), np.clip(np.std(t_gs, axis=1), 0.015, 1.0),
                        w_tc, w_cc, rng_seed=0, te_rul_samples=t_rs, te_g_samples=t_gs,
                    )
                )

            set_seed(seed * 10000 + fold * 100 + 6)
            dd_net, dd_mu, dd_sd, _ = _train_generative_torch(
                DDIMDiffusionForecaster(use_pinning=True), "ddim",
                tr_sx, ds_tr["seq_m"], tr_tx, tr_y_pin,
                es_sx, ds_es["seq_m"], es_tx, ds_es["log_rul"], ds_es["g_true"],
            )
            _sample_generative_torch(dd_net, "ddim", te_sx[:8], ds_te["seq_m"][:8], te_tx[:8], dd_mu, dd_sd, 64, 10, 0)
            for st in ddim_steps:
                es_rs, es_gs, _ = _sample_generative_torch(dd_net, "ddim", es_sx, ds_es["seq_m"], es_tx, dd_mu, dd_sd, 64, st, seed * 100 + fold)
                gr, gg = _calibrate_posthoc_ensemble_on_es(ds_es["log_rul"], ds_es["g_true"], es_rs, es_gs)
                c_rs0, c_gs0, _ = _sample_generative_torch(dd_net, "ddim", ca_sx, ds_ca["seq_m"], ca_tx, dd_mu, dd_sd, 64, st, seed * 100 + fold * 10 + 1)
                t_rs0, t_gs0, ms_c = _sample_generative_torch(dd_net, "ddim", te_sx, ds_te["seq_m"], te_tx, dd_mu, dd_sd, 64, st, seed * 100 + fold * 10 + 2)
                ms_lat["DDIM_Diffusion"][st].append(ms_c)
                c_rs, c_gs = _apply_posthoc_ensemble_scale(c_rs0, c_gs0, gr, gg)
                t_rs, t_gs = _apply_posthoc_ensemble_scale(t_rs0, t_gs0, gr, gg)
                f_dd[st].append(
                    _summarize_model_eval(
                        SOH_full, eol_cycle, knee_cycle, k_ev, ds_te["cell_idx"], ds_te["soh_obs_seq"],
                        ds_ca["soh_k"], ds_ca["log_rul"], ds_ca["g_true"], ds_te["soh_k"], ds_te["log_rul"], ds_te["g_true"],
                        np.median(np.log(c_rs), axis=1), np.clip(np.std(np.log(c_rs), axis=1), 0.04, 2.0),
                        np.median(c_gs, axis=1), np.clip(np.std(c_gs, axis=1), 0.015, 1.0),
                        np.median(np.log(t_rs), axis=1), np.clip(np.std(np.log(t_rs), axis=1), 0.04, 2.0),
                        np.median(t_gs, axis=1), np.clip(np.std(t_gs, axis=1), 0.015, 1.0),
                        w_tc, w_cc, rng_seed=0, te_rul_samples=t_rs, te_g_samples=t_gs,
                    )
                )
            GLOBAL_HW_GUARD.check(f"partB_s{seed}_f{fold}")

        for st in flow_steps:
            recs["FlowLife_Heun"][st].append(_pool_fold_evals(f_fl[st], cohort_id)[0])
        for st in ddim_steps:
            recs["DDIM_Diffusion"][st].append(_pool_fold_evals(f_dd[st], cohort_id)[0])

    out = {"K": k_ev, "seeds": seeds, "FlowLife_Heun": {}, "DDIM_Diffusion": {}}
    for fam, s_list, nfe_mult in [("FlowLife_Heun", flow_steps, 2), ("DDIM_Diffusion", ddim_steps, 1)]:
        for st in s_list:
            ms = recs[fam][st]
            out[fam][str(st)] = {
                "n_steps": st,
                "nfe": st * nfe_mult,
                "infer_ms_per_cell": round(float(np.mean(ms_lat[fam][st])), 3),
                **{
                    sk: round(float(np.nanmean([x[sk] for x in ms])), 4)
                    for sk in ("rc_rmse_pp", "shape_rmse_pp", "f_crps_pp", "e_score_pp", "rul_mae", "knee_mae", "loc_jt_picp90", "loc_mpiw90_pp", "tv_rough_pp")
                },
            }
            print(f"  [Pareto] {fam:15s} steps={st:3d} (NFE={st*nfe_mult:3d}) | ms/cell={out[fam][str(st)]['infer_ms_per_cell']:.3f} | Sh={out[fam][str(st)]['shape_rmse_pp']:.3f} | F-CRPS={out[fam][str(st)]['f_crps_pp']:.3f} | L_W={out[fam][str(st)]['loc_mpiw90_pp']:.2f}")
    return out


# ==============================================================================
# PART C: COMPLETE 4-Laboratory Leave-One-Laboratory-Out (LOLO) Transfer
# ==============================================================================
def _parse_snl_meta(name: str) -> Tuple[str, str]:
    parts = str(name).split("_")
    chem = parts[2] if len(parts) > 2 else "UNK"
    temp = parts[3] if len(parts) > 3 else "UNK"
    return chem, temp


def _run_single_lolo_lab(d: Dict[str, np.ndarray], target_cohort_idx: int, seeds: List[int]) -> Dict:
    X_early, QV_early, SOH_full = d["X_early"], d["QV_early"], d["SOH_full"]
    eol_cycle, knee_cycle, cohort_id, q_init = d["eol_cycle"], d["knee_cycle"], d["cohort_id"], d["q_init"]
    cell_names, rep_group = d["cell_names"], d["replicate_group"]
    tgt_name = COHORTS[target_cohort_idx]

    src_cohorts = [c for c in range(len(COHORTS)) if c != target_cohort_idx]
    src_all = np.where(cohort_id != target_cohort_idx)[0]
    tgt_all = np.where(cohort_id == target_cohort_idx)[0]
    models_cl = ["LightGBM_Direct", "BiGRU_Seq2Traj", "PatchTransformer", "FlowBatt_PadGrid", "DualAxis_VanillaCFM", "FlowLife_CP"]

    zs_recs = {k: {m: [] for m in models_cl} for k in K_EVAL_LIST}
    fs_grp_recs = {k: {m: [] for m in models_cl} for k in K_EVAL_LIST}
    fs_exch_recs = {k: {m: [] for m in models_cl} for k in K_EVAL_LIST}
    temp_vals: Dict[int, Dict[str, List[Dict]]] = {k: {} for k in K_EVAL_LIST}
    chem_vals: Dict[int, Dict[str, List[Dict]]] = {k: {} for k in K_EVAL_LIST}

    # Train ONCE per (target_lab, seed) on Variable-K TRAIN_K_GRID and evaluate BOTH K=50 and K=100 (zero retraining!)
    for seed in seeds:
        rng_sp = np.random.default_rng(7000 + target_cohort_idx * 100 + seed)
        tr_l, es_l, ca_l = [], [], []
        for ci in src_cohorts:
            c_idx = rng_sp.permutation(src_all[cohort_id[src_all] == ci])
            n_ca = max(6, int(round(0.15 * len(c_idx))))
            n_es = max(6, int(round(0.15 * len(c_idx))))
            ca_l.append(c_idx[:n_ca])
            es_l.append(c_idx[n_ca : n_ca + n_es])
            tr_l.append(c_idx[n_ca + n_es :])
        tr_idx = np.sort(np.concatenate(tr_l))
        es_idx = np.sort(np.concatenate(es_l))
        src_cal_idx = np.sort(np.concatenate(ca_l))

        ds_tr = _build_multi_k_dataset(tr_idx, X_early, QV_early, SOH_full, eol_cycle, q_init, TRAIN_K_GRID, is_eval=False)
        ds_es = _build_multi_k_dataset(es_idx, X_early, QV_early, SOH_full, eol_cycle, q_init, K_EVAL_LIST, is_eval=False)
        sc = _fit_feature_scalers(ds_tr["seq_x"], ds_tr["seq_m"], ds_tr["tab_x"])
        tr_sx, tr_tx = _apply_scalers(ds_tr["seq_x"], ds_tr["seq_m"], ds_tr["tab_x"], sc)
        es_sx, es_tx = _apply_scalers(ds_es["seq_x"], ds_es["seq_m"], ds_es["tab_x"], sc)
        tr_y_pin = np.concatenate([ds_tr["log_rul"][:, None], ds_tr["g_int"]], axis=-1)

        eval_k_packs = {}
        for k_ev in K_EVAL_LIST:
            ds_tr_k = _build_multi_k_dataset(tr_idx, X_early, QV_early, SOH_full, eol_cycle, q_init, [k_ev], is_eval=False)
            ds_src_ca = _build_multi_k_dataset(src_cal_idx, X_early, QV_early, SOH_full, eol_cycle, q_init, [k_ev], is_eval=True)
            ds_tgt = _build_multi_k_dataset(tgt_all, X_early, QV_early, SOH_full, eol_cycle, q_init, [k_ev], is_eval=True)
            _, tk_tx = _apply_scalers(ds_tr_k["seq_x"], ds_tr_k["seq_m"], ds_tr_k["tab_x"], sc)
            ca_sx, ca_tx = _apply_scalers(ds_src_ca["seq_x"], ds_src_ca["seq_m"], ds_src_ca["tab_x"], sc)
            tg_sx, tg_tx = _apply_scalers(ds_tgt["seq_x"], ds_tgt["seq_m"], ds_tgt["tab_x"], sc)
            kern_src = fit_symmetric_loc_kernel(tk_tx, n_components=6, k_nn_frac=0.06, eta_floor=0.02)
            eval_k_packs[k_ev] = (ds_src_ca, ca_sx, ca_tx, ds_tgt, tg_sx, tg_tx, kern_src, kern_src.kernel_matrix(tg_tx, ca_tx), kern_src.kernel_matrix(ca_tx, ca_tx))

        def _eval_pair(k_ev: int, mname: str, c_lr, c_ls, c_g, c_gs, t_lr, t_ls, t_g, t_gs, t_rs=None, t_gsamp=None):
            ds_src_ca, _, _, ds_tgt, _, tg_tx, kern_src, w_tg_ca, w_ca_ca = eval_k_packs[k_ev]
            r_zs = _summarize_model_eval(
                SOH_full, eol_cycle, knee_cycle, k_ev, ds_tgt["cell_idx"], ds_tgt["soh_obs_seq"],
                ds_src_ca["soh_k"], ds_src_ca["log_rul"], ds_src_ca["g_true"],
                ds_tgt["soh_k"], ds_tgt["log_rul"], ds_tgt["g_true"],
                c_lr, c_ls, c_g, c_gs, t_lr, t_ls, t_g, t_gs,
                w_tg_ca, w_ca_ca, rng_seed=seed * 100 + k_ev, te_rul_samples=t_rs, te_g_samples=t_gsamp,
            )
            tgt_denom = np.clip(ds_tgt["soh_k"] - EOL_THRESH, 0.015, None)[:, None]
            tgt_soh_t = EOL_THRESH + tgt_denom * ds_tgt["g_true"]
            tgt_soh_p = EOL_THRESH + tgt_denom * t_g
            tgt_soh_s = tgt_denom * t_gs
            mc_cov_zs = None
            if t_gsamp is not None:
                mc_lo = np.quantile(EOL_THRESH + tgt_denom[:, None, :] * t_gsamp, CONFORMAL_ALPHA / 2.0, axis=1)
                mc_hi = np.quantile(EOL_THRESH + tgt_denom[:, None, :] * t_gsamp, 1.0 - CONFORMAL_ALPHA / 2.0, axis=1)
                mc_r = evaluate_functional_conformal(
                    tgt_soh_t, tgt_soh_p, tgt_soh_s, tgt_soh_t, tgt_soh_p, tgt_soh_s,
                    alpha=CONFORMAL_ALPHA, mode="mc_raw", mc_lower_te=mc_lo, mc_upper_te=mc_hi, interior_only=True,
                )
                mc_cov_zs = float(mc_r.joint_picp)

            def _fm(a: np.ndarray) -> float:
                f = a[np.isfinite(a)]
                return float(np.mean(f)) if len(f) > 0 else float("nan")

            zs_recs[k_ev][mname].append({
                "n_target": len(ds_tgt["cell_idx"]),
                "rc_rmse_pp": float(np.mean(r_zs["rc_rmse_pp"])),
                "shape_rmse_pp": float(np.mean(r_zs["shape_rmse_pp"])),
                "f_crps_pp": float(np.mean(r_zs["f_crps_pp"])),
                "e_score_pp": float(np.mean(r_zs["e_score_pp"])),
                "rul_mae": float(np.mean(r_zs["rul_ae"])),
                "knee_mae": float(np.mean(r_zs["knee_ae"])),
                "mc_raw_jt_picp90": mc_cov_zs,
                "src_glob_jt_picp90": float(np.mean(r_zs["glob_cov"])),
                "src_glob_mpiw90_pp": _fm(r_zs["glob_mpiw_pp"]),
                "src_loc_jt_picp90": float(np.mean(r_zs["loc_cov"])),
                "src_loc_mpiw90_pp": _fm(r_zs["loc_mpiw_pp"]),
                "src_loc_inf_rate_pct": 100.0 * float(np.mean(~np.isfinite(r_zs["loc_mpiw_pp"]))),
            })

            tgt_groups = rep_group[ds_tgt["cell_idx"]]
            u_g = np.unique(tgt_groups)
            n_t = len(ds_tgt["cell_idx"])
            for mode_fs, bucket in [("group_disjoint", fs_grp_recs[k_ev]), ("exchangeable_cell", fs_exch_recs[k_ev])]:
                fg_cov, fg_w, fl_cov, fl_w, fl_inf, fr_cov, fr_w, cal_ns = [], [], [], [], [], [], [], []
                for rep in range(20):
                    rng_fs = np.random.default_rng(9000 + target_cohort_idx * 500 + seed * 100 + rep)
                    cal_mask = np.zeros(n_t, dtype=bool)
                    if mode_fs == "group_disjoint" and len(u_g) >= 6:
                        for g in rng_fs.permutation(u_g):
                            if np.sum(cal_mask) >= 12:
                                break
                            cal_mask |= (tgt_groups == g)
                    else:
                        cal_mask[rng_fs.choice(n_t, size=min(12, n_t // 3), replace=False)] = True
                    te_mask = ~cal_mask
                    if np.sum(cal_mask) < 10 or np.sum(te_mask) < 10:
                        continue
                    cal_ns.append(int(np.sum(cal_mask)))
                    r_g = evaluate_functional_conformal(
                        tgt_soh_t[cal_mask], tgt_soh_p[cal_mask], tgt_soh_s[cal_mask],
                        tgt_soh_t[te_mask], tgt_soh_p[te_mask], tgt_soh_s[te_mask],
                        alpha=CONFORMAL_ALPHA, mode="sup_cp", interior_only=True,
                    )
                    w_tc_fs = kern_src.kernel_matrix(tg_tx[te_mask], tg_tx[cal_mask])
                    w_cc_fs = kern_src.kernel_matrix(tg_tx[cal_mask], tg_tx[cal_mask])
                    r_l = evaluate_functional_conformal(
                        tgt_soh_t[cal_mask], tgt_soh_p[cal_mask], tgt_soh_s[cal_mask],
                        tgt_soh_t[te_mask], tgt_soh_p[te_mask], tgt_soh_s[te_mask],
                        alpha=CONFORMAL_ALPHA, mode="guan_lcp", interior_only=True,
                        loc_weights_te_cal=w_tc_fs, loc_weights_cal_cal=w_cc_fs,
                    )
                    rr_g = evaluate_rul_conformal(
                        ds_tgt["log_rul"][cal_mask], t_lr[cal_mask], t_ls[cal_mask],
                        np.exp(ds_tgt["log_rul"][te_mask]), t_lr[te_mask], t_ls[te_mask], alpha=CONFORMAL_ALPHA,
                    )
                    fg_cov.append(r_g.joint_picp); fg_w.append(r_g.mpiw_pp)
                    fl_cov.append(r_l.joint_picp); fl_w.append(r_l.mpiw_pp); fl_inf.append(100.0 * r_l.inf_rate)
                    fr_cov.append(float(np.mean(rr_g["per_cell_cov"])))
                    fr_w.append(_fm(rr_g["per_cell_width"]))
                fin_gw = [x for x in fg_w if np.isfinite(x)]
                fin_lw = [x for x in fl_w if np.isfinite(x)]
                fin_rw = [x for x in fr_w if np.isfinite(x)]
                bucket[mname].append({
                    "fewshot_cal_n_min": min(cal_ns) if cal_ns else 12,
                    "fewshot_cal_n_max": max(cal_ns) if cal_ns else 12,
                    "fewshot_cal_n_mean": float(np.mean(cal_ns)) if cal_ns else 12.0,
                    "tgt_glob_jt_picp90": float(np.mean(fg_cov)),
                    "tgt_glob_mpiw90_pp": float(np.mean(fin_gw)) if fin_gw else float("nan"),
                    "tgt_loc_jt_picp90": float(np.mean(fl_cov)),
                    "tgt_loc_mpiw90_pp": float(np.mean(fin_lw)) if fin_lw else float("nan"),
                    "tgt_loc_inf_rate_pct": float(np.mean(fl_inf)),
                    "tgt_rul_picp90": float(np.mean(fr_cov)),
                    "tgt_rul_mpiw90": float(np.mean(fin_rw)) if fin_rw else float("nan"),
                })

            if target_cohort_idx == 3 and mname == "FlowLife_CP":
                metas = [_parse_snl_meta(cell_names[ci]) for ci in ds_tgt["cell_idx"]]
                chems = np.array([x[0] for x in metas])
                temps = np.array([x[1] for x in metas])
                for tv in sorted(set(temps.tolist())):
                    mt = temps == tv
                    temp_vals[k_ev].setdefault(tv, []).append({
                        "n": int(np.sum(mt)),
                        "rc_rmse_pp": float(np.mean(r_zs["rc_rmse_pp"][mt])),
                        "shape_rmse_pp": float(np.mean(r_zs["shape_rmse_pp"][mt])),
                        "f_crps_pp": float(np.mean(r_zs["f_crps_pp"][mt])),
                        "rul_mae": float(np.mean(r_zs["rul_ae"][mt])),
                        "src_glob_picp90": float(np.mean(r_zs["glob_cov"][mt])),
                        "src_loc_picp90": float(np.mean(r_zs["loc_cov"][mt])),
                        "src_loc_inf_pct": 100.0 * float(np.mean(~np.isfinite(r_zs["loc_mpiw_pp"][mt]))),
                    })
                for cv in sorted(set(chems.tolist())):
                    mc = chems == cv
                    chem_vals[k_ev].setdefault(cv, []).append({
                        "n": int(np.sum(mc)),
                        "rc_rmse_pp": float(np.mean(r_zs["rc_rmse_pp"][mc])),
                        "shape_rmse_pp": float(np.mean(r_zs["shape_rmse_pp"][mc])),
                        "f_crps_pp": float(np.mean(r_zs["f_crps_pp"][mc])),
                        "rul_mae": float(np.mean(r_zs["rul_ae"][mc])),
                        "src_glob_picp90": float(np.mean(r_zs["glob_cov"][mc])),
                        "src_loc_picp90": float(np.mean(r_zs["loc_cov"][mc])),
                        "src_loc_inf_pct": 100.0 * float(np.mean(~np.isfinite(r_zs["loc_mpiw_pp"][mc]))),
                    })

        # 1. LightGBM
        set_seed(seed * 10000 + target_cohort_idx * 100 + 1)
        lgb_m = FairLGBMDirectModel(seed=seed * 10, use_pinning=True).fit(tr_tx, ds_tr["log_rul"], ds_tr["g_true"], es_tx, ds_es["log_rul"], ds_es["g_true"])
        elr, els, eg, egs = lgb_m.predict(es_tx)
        gr, gg = _calibrate_posthoc_gaussian_on_es(ds_es["log_rul"], ds_es["g_true"], elr, els, eg, egs)
        for k_ev, (_, _, ca_tx, _, _, tg_tx, _, _, _) in eval_k_packs.items():
            c_lr, c_ls, c_g, c_gs = lgb_m.predict(ca_tx)
            t_lr, t_ls, t_g, t_gs = lgb_m.predict(tg_tx)
            _eval_pair(k_ev, "LightGBM_Direct", c_lr, c_ls * gr, c_g, c_gs * gg, t_lr, t_ls * gr, t_g, t_gs * gg)

        # 2 & 3. BiGRU & PatchTransformer
        for m_id, (mname, mfn) in enumerate([("BiGRU_Seq2Traj", lambda: BiGRUSeq2Traj(use_pinning=True)), ("PatchTransformer", lambda: PatchTransformerForecaster(use_pinning=True))], start=2):
            set_seed(seed * 10000 + target_cohort_idx * 100 + m_id)
            mdl, ymu, ysd, _ = _train_deterministic_torch(mfn(), tr_sx, ds_tr["seq_m"], tr_tx, tr_y_pin, es_sx, ds_es["seq_m"], es_tx, ds_es["log_rul"], ds_es["g_true"])
            elr, els, eg, egs, _ = _predict_deterministic_torch(mdl, es_sx, ds_es["seq_m"], es_tx, ymu, ysd)
            gr, gg = _calibrate_posthoc_gaussian_on_es(ds_es["log_rul"], ds_es["g_true"], elr, els, eg, egs)
            for k_ev, (ds_src_ca, ca_sx, ca_tx, ds_tgt, tg_sx, tg_tx, _, _, _) in eval_k_packs.items():
                c_lr, c_ls, c_g, c_gs, _ = _predict_deterministic_torch(mdl, ca_sx, ds_src_ca["seq_m"], ca_tx, ymu, ysd)
                t_lr, t_ls, t_g, t_gs, _ = _predict_deterministic_torch(mdl, tg_sx, ds_tgt["seq_m"], tg_tx, ymu, ysd)
                _eval_pair(k_ev, mname, c_lr, c_ls * gr, c_g, c_gs * gg, t_lr, t_ls * gr, t_g, t_gs * gg)

        # 4, 5, 6. Generative Flow models
        for m_id, (mname, nfn, kind, ty) in enumerate([
            ("FlowBatt_PadGrid", lambda: FixedGridFlowBattForecaster(grid_m=SHAPE_M), "fixed_grid", ds_tr["soh_pad"]),
            ("DualAxis_VanillaCFM", lambda: ConditionalFlowForecaster(mode="unconstrained", use_pinning=True), "flow", tr_y_pin),
            ("FlowLife_CP", lambda: ConditionalFlowForecaster(mode="sobolev_gp"), "flow", tr_y_pin),
        ], start=5):
            set_seed(seed * 10000 + target_cohort_idx * 100 + m_id)
            net, ymu, ysd, _ = _train_generative_torch(
                nfn(), kind, tr_sx, ds_tr["seq_m"], tr_tx, ty,
                es_sx, ds_es["seq_m"], es_tx, ds_es["log_rul"], ds_es["g_true"], es_soh_pad=ds_es["soh_pad"],
            )
            es_rs, es_gs, _ = _sample_generative_torch(net, kind, es_sx, ds_es["seq_m"], es_tx, ymu, ysd, 64, 12, seed * 100, soh_k=ds_es["soh_k"])
            gr, gg = _calibrate_posthoc_ensemble_on_es(ds_es["log_rul"], ds_es["g_true"], es_rs, es_gs)
            for k_ev, (ds_src_ca, ca_sx, ca_tx, ds_tgt, tg_sx, tg_tx, _, _, _) in eval_k_packs.items():
                c_rs0, c_gs0, _ = _sample_generative_torch(net, kind, ca_sx, ds_src_ca["seq_m"], ca_tx, ymu, ysd, 64, 12, seed * 100 + k_ev + 1, soh_k=ds_src_ca["soh_k"])
                t_rs0, t_gs0, _ = _sample_generative_torch(net, kind, tg_sx, ds_tgt["seq_m"], tg_tx, ymu, ysd, 64, 12, seed * 100 + k_ev + 2, soh_k=ds_tgt["soh_k"])
                c_rs, c_gs = _apply_posthoc_ensemble_scale(c_rs0, c_gs0, gr, gg)
                t_rs, t_gs = _apply_posthoc_ensemble_scale(t_rs0, t_gs0, gr, gg)
                _eval_pair(
                    k_ev, mname,
                    np.median(np.log(c_rs), axis=1), np.clip(np.std(np.log(c_rs), axis=1), 0.04, 2.0),
                    np.median(c_gs, axis=1), np.clip(np.std(c_gs, axis=1), 0.015, 1.0),
                    np.median(np.log(t_rs), axis=1), np.clip(np.std(np.log(t_rs), axis=1), 0.04, 2.0),
                    np.median(t_gs, axis=1), np.clip(np.std(t_gs, axis=1), 0.015, 1.0),
                    t_rs=t_rs, t_gsamp=t_gs,
                )
        GLOBAL_HW_GUARD.check(f"partC_lolo_{tgt_name}_s{seed}")

    out_k = {}
    for k_ev in K_EVAL_LIST:
        print(f"\n=== [Part C 4-Lab LOLO -> {tgt_name} | K={k_ev} (3-Seed Mean)] ===")
        mod_out = {}
        for m in models_cl:
            def _agg_dict_list(dl: List[Dict]) -> Dict:
                out_d = {}
                for sk in dl[0].keys():
                    vals = [x[sk] for x in dl if x[sk] is not None and np.isfinite(x[sk])]
                    if sk == "fewshot_cal_n_min":
                        out_d[sk] = int(min(vals)) if vals else 12
                    elif sk == "fewshot_cal_n_max":
                        out_d[sk] = int(max(vals)) if vals else 12
                    else:
                        out_d[sk] = round(float(np.mean(vals)), 4) if vals else None
                return out_d
            zs_m = _agg_dict_list(zs_recs[k_ev][m])
            fsg_m = _agg_dict_list(fs_grp_recs[k_ev][m])
            fse_m = _agg_dict_list(fs_exch_recs[k_ev][m])
            mod_out[m] = {
                "zero_shot_source_cal": zs_m,
                "fewshot_12cell_target_cal_group_disjoint": fsg_m,
                "fewshot_12cell_target_cal_exchangeable": fse_m,
            }
            print(
                f"  {m:20s} | Sh={zs_m['shape_rmse_pp']:.3f} | F-CRPS={zs_m['f_crps_pp']:.3f} | RUL={zs_m['rul_mae']:5.1f} | "
                f"SrcG={zs_m['src_glob_jt_picp90']:.3f} | FS12_Grp={fsg_m['tgt_glob_jt_picp90']:.3f}(W={fsg_m['tgt_glob_mpiw90_pp']}) | "
                f"FS12_Exch={fse_m['tgt_glob_jt_picp90']:.3f}(W={fse_m['tgt_glob_mpiw90_pp']})"
            )
        pack = {"models": mod_out}
        if target_cohort_idx == 3:
            pack["flowlife_snl_breakdown"] = {
                "by_temp": {
                    tv: {sk: round(float(np.mean([x[sk] for x in vlist])), 4) for sk in vlist[0].keys()}
                    for tv, vlist in temp_vals[k_ev].items()
                },
                "by_chem": {
                    cv: {sk: round(float(np.mean([x[sk] for x in vlist])), 4) for sk in vlist[0].keys()}
                    for cv, vlist in chem_vals[k_ev].items()
                },
            }
        out_k[f"K={k_ev}"] = pack
    return out_k


def run_part_c_all_4lab_lolo(d: Dict[str, np.ndarray], seeds: List[int]) -> Dict:
    out_all = {}
    for c_idx, cname in enumerate(COHORTS):
        out_all[f"to_{cname}"] = _run_single_lolo_lab(d, target_cohort_idx=c_idx, seeds=seeds)
    return out_all


# ==============================================================================
# PART D: Multi-Seed Pure Data-Driven Early-Telemetry XAI (3 Seeds)
# ==============================================================================
def run_part_d_xai(d: Dict[str, np.ndarray], seeds: List[int]) -> Dict:
    X_early, QV_early, SOH_full = d["X_early"], d["QV_early"], d["SOH_full"]
    eol_cycle, cohort_id, q_init = d["eol_cycle"], d["cohort_id"], d["q_init"]
    fold_id_multi = d["fold_id_multi"] if "fold_id_multi" in d else np.repeat(d["fold_id"][None, :], len(seeds), axis=0)

    feature_groups = [
        ("SOH_Slope_Accel", list(range(0, 16)), [0, 1, 2, 16, 17]),
        ("Early_dQV_Shift", list(range(16, 25)) + list(range(42, 50)), [18, 19, 20, 21, 22, 23]),
        ("Voltage_Quantiles", list(range(29, 35)), [6, 7, 8, 9, 10]),
        ("Capacity_CE_Energy", [25, 26, 27, 28, 41], [3, 4, 5]),
        ("CRate_Duration", [35, 36, 37], [11, 12, 13]),
        ("Temp_and_Qnom", [38, 39, 40], [14, 15]),
    ]
    assert sorted(sum([g[1] for g in feature_groups], [])) == list(range(50))
    assert sorted(sum([g[2] for g in feature_groups], [])) == list(range(24))

    k_ev = 100
    print(f"\n=== [Part D Multi-Seed Pure Data-Driven XAI | Seeds={seeds} | K={k_ev}] ===")
    base_rul, base_sh, base_fcrps = [], [], []
    perm_deltas = {g[0]: {"d_rul_mae": [], "d_shape_rmse_pp": [], "d_f_crps_pp": []} for g in feature_groups}
    attn_all, attn_cohs = [], []
    attn_k50_all, attn_k50_cohs = [], []

    for s_idx, seed in enumerate(seeds):
        fold_id = fold_id_multi[s_idx % len(fold_id_multi)]
        for fold in range(N_OUTER_FOLDS):
            tr_idx, es_idx, _, te_idx = _split_fold_4way(fold_id, cohort_id, test_fold=fold, rng_salt=s_idx)
            ds_tr = _build_multi_k_dataset(tr_idx, X_early, QV_early, SOH_full, eol_cycle, q_init, TRAIN_K_GRID, is_eval=False)
            ds_es = _build_multi_k_dataset(es_idx, X_early, QV_early, SOH_full, eol_cycle, q_init, K_EVAL_LIST, is_eval=False)
            ds_te = _build_multi_k_dataset(te_idx, X_early, QV_early, SOH_full, eol_cycle, q_init, [k_ev], is_eval=True)
            ds_te50 = _build_multi_k_dataset(te_idx, X_early, QV_early, SOH_full, eol_cycle, q_init, [50], is_eval=True)
            sc = _fit_feature_scalers(ds_tr["seq_x"], ds_tr["seq_m"], ds_tr["tab_x"])
            tr_sx, tr_tx = _apply_scalers(ds_tr["seq_x"], ds_tr["seq_m"], ds_tr["tab_x"], sc)
            es_sx, es_tx = _apply_scalers(ds_es["seq_x"], ds_es["seq_m"], ds_es["tab_x"], sc)
            te_sx, te_tx = _apply_scalers(ds_te["seq_x"], ds_te["seq_m"], ds_te["tab_x"], sc)
            te50_sx, _ = _apply_scalers(ds_te50["seq_x"], ds_te50["seq_m"], ds_te50["tab_x"], sc)

            set_seed(seed * 10000 + fold * 100)
            net, ymu, ysd, _ = _train_generative_torch(
                ConditionalFlowForecaster(mode="sobolev_gp"), "flow",
                tr_sx, ds_tr["seq_m"], tr_tx, np.concatenate([ds_tr["log_rul"][:, None], ds_tr["g_int"]], axis=-1),
                es_sx, ds_es["seq_m"], es_tx, ds_es["log_rul"], ds_es["g_true"],
            )
            es_rs, es_gs, _ = _sample_generative_torch(net, "flow", es_sx, ds_es["seq_m"], es_tx, ymu, ysd, 64, 12, seed * 100 + fold)
            gr, gg = _calibrate_posthoc_ensemble_on_es(ds_es["log_rul"], ds_es["g_true"], es_rs, es_gs)

            w100 = net.encoder.extract_cycle_attention(
                torch.from_numpy(te_sx).to(DEVICE), torch.from_numpy(ds_te["seq_m"]).to(DEVICE)
            ).cpu().numpy()
            attn_all.append(w100)
            attn_cohs.append(cohort_id[ds_te["cell_idx"]])
            w50 = net.encoder.extract_cycle_attention(
                torch.from_numpy(te50_sx).to(DEVICE), torch.from_numpy(ds_te50["seq_m"]).to(DEVICE)
            ).cpu().numpy()
            attn_k50_all.append(w50[:, :50])
            attn_k50_cohs.append(cohort_id[ds_te50["cell_idx"]])

            def _score_te(sx_u: np.ndarray, tx_u: np.ndarray) -> Tuple[float, float, float]:
                rs0, gs0, _ = _sample_generative_torch(net, "flow", sx_u, ds_te["seq_m"], tx_u, ymu, ysd, 32, 12, seed * 100 + fold)
                rs, gs = _apply_posthoc_ensemble_scale(rs0, gs0, gr, gg)
                rul_t = np.exp(ds_te["log_rul"])
                rul_p = np.median(rs, axis=1)
                denom = np.clip(ds_te["soh_k"] - EOL_THRESH, 0.015, None)[:, None]
                soh_t = (EOL_THRESH + denom * ds_te["g_true"]) * 100.0
                soh_p = (EOL_THRESH + denom * np.median(gs, axis=1)) * 100.0
                soh_s = (EOL_THRESH + denom[:, None, :] * gs) * 100.0
                fcrps = float(np.mean([crps_ensemble_1d(soh_t[:, m], soh_s[:, :, m]) for m in range(SHAPE_M - 1)]))
                sh = float(np.mean(np.sqrt(np.mean((soh_t[:, :-1] - soh_p[:, :-1]) ** 2, axis=1))))
                rmae = float(np.mean(np.abs(rul_t - rul_p)))
                return rmae, sh, fcrps

            b_r, b_s, b_c = _score_te(te_sx, te_tx)
            base_rul.append(b_r); base_sh.append(b_s); base_fcrps.append(b_c)

            rng_p = np.random.default_rng(5000 + seed * 10 + fold)
            for gname, t_cols, s_cols in feature_groups:
                dr_l, ds_l, dc_l = [], [], []
                for _ in range(8):
                    perm = rng_p.permutation(len(te_tx))
                    sx_p = te_sx.copy()
                    tx_p = te_tx.copy()
                    tx_p[:, t_cols] = tx_p[perm][:, t_cols]
                    sx_p[:, :, s_cols] = sx_p[perm][:, :, s_cols]
                    pr, ps, pc = _score_te(sx_p, tx_p)
                    dr_l.append(pr - b_r); ds_l.append(ps - b_s); dc_l.append(pc - b_c)
                perm_deltas[gname]["d_rul_mae"].append(float(np.mean(dr_l)))
                perm_deltas[gname]["d_shape_rmse_pp"].append(float(np.mean(ds_l)))
                perm_deltas[gname]["d_f_crps_pp"].append(float(np.mean(dc_l)))
        GLOBAL_HW_GUARD.check(f"partD_xai_s{seed}")

    w100_cat = np.concatenate(attn_all, axis=0)
    c100_cat = np.concatenate(attn_cohs, axis=0)
    w50_cat = np.concatenate(attn_k50_all, axis=0)
    c50_cat = np.concatenate(attn_k50_cohs, axis=0)

    perm_summary = {}
    for gname, t_cols, s_cols in feature_groups:
        perm_summary[gname] = {
            "n_tab_cols": len(t_cols),
            "n_seq_channels": len(s_cols),
            "d_rul_mae_mean": round(float(np.mean(perm_deltas[gname]["d_rul_mae"])), 2),
            "d_rul_mae_std": round(float(np.std(perm_deltas[gname]["d_rul_mae"], ddof=1)), 2),
            "d_shape_rmse_pp_mean": round(float(np.mean(perm_deltas[gname]["d_shape_rmse_pp"])), 4),
            "d_shape_rmse_pp_std": round(float(np.std(perm_deltas[gname]["d_shape_rmse_pp"], ddof=1)), 4),
            "d_f_crps_pp_mean": round(float(np.mean(perm_deltas[gname]["d_f_crps_pp"])), 4),
            "d_f_crps_pp_std": round(float(np.std(perm_deltas[gname]["d_f_crps_pp"], ddof=1)), 4),
        }
        print(f"  [XAI Perm] {gname:20s} ({len(t_cols):2d}T+{len(s_cols)}S) | +dRUL={perm_summary[gname]['d_rul_mae_mean']:6.1f} | +dSh={perm_summary[gname]['d_shape_rmse_pp_mean']:.3f} | +dFCRPS={perm_summary[gname]['d_f_crps_pp_mean']:.3f}")

    return {
        "K": k_ev,
        "seeds": seeds,
        "base_rul_mae": round(float(np.mean(base_rul)), 2),
        "base_shape_rmse_pp": round(float(np.mean(base_sh)), 4),
        "base_f_crps_pp": round(float(np.mean(base_fcrps)), 4),
        "group_permutation_importance": perm_summary,
        "cycle_attention_k100": {
            "overall_mean": [round(float(x), 6) for x in np.mean(w100_cat, axis=0)],
            "overall_std": [round(float(x), 6) for x in np.std(w100_cat, axis=0)],
            "by_cohort_mean": {
                COHORTS[ci]: [round(float(x), 6) for x in np.mean(w100_cat[c100_cat == ci], axis=0)]
                for ci in range(len(COHORTS))
            },
        },
        "cycle_attention_k50": {
            "overall_mean": [round(float(x), 6) for x in np.mean(w50_cat, axis=0)],
            "by_cohort_mean": {
                COHORTS[ci]: [round(float(x), 6) for x in np.mean(w50_cat[c50_cat == ci], axis=0)]
                for ci in range(len(COHORTS))
            },
        },
    }


def main() -> None:
    t0 = time.time()
    d = dict(np.load(CACHE_DIR / "flowlife_cache.npz", allow_pickle=True))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_p = RESULTS_DIR / "flowlife_paper_ablations_results.json"

    res = {
        "idea_id": "idea007",
        "version": "v2_unified_single_ref_4lab_lolo",
        "suite": "FlowLife-CP V2 Unified 5-Seed Ablations + ODE/v-Pred DDIM Pareto + Full 4-Lab LOLO + Multi-Seed XAI",
        "device": str(DEVICE),
        "seeds_part_a_5": PAPER_SEEDS_5,
        "seeds_part_bcd_3": GROUP_SEEDS_3,
    }
    res["part_a_ablations"] = run_part_a_ablations(d, PAPER_SEEDS_5)
    out_p.write_text(json.dumps(_sanitize_json_obj(res), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"[CHECKPOINT] Saved Part A Unified 5-Seed Ablations -> {out_p} (elapsed {time.time()-t0:.1f}s)")

    res["part_b_ode_pareto"] = run_part_b_ode_pareto(d, GROUP_SEEDS_3)
    out_p.write_text(json.dumps(_sanitize_json_obj(res), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"[CHECKPOINT] Saved Part B Pareto -> {out_p} (elapsed {time.time()-t0:.1f}s)")

    res["part_c_lolo_all4"] = run_part_c_all_4lab_lolo(d, GROUP_SEEDS_3)
    # Keep convenient alias for SNL breakdown scripts
    res["part_c_crosslab_snl"] = res["part_c_lolo_all4"]["to_SNL"]
    out_p.write_text(json.dumps(_sanitize_json_obj(res), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"[CHECKPOINT] Saved Part C Complete 4-Lab LOLO -> {out_p} (elapsed {time.time()-t0:.1f}s)")

    res["part_d_xai"] = run_part_d_xai(d, GROUP_SEEDS_3)
    res["total_elapsed_s"] = round(time.time() - t0, 1)
    res["hw_telemetry"] = GLOBAL_HW_GUARD.summary_dict()
    out_p.write_text(json.dumps(_sanitize_json_obj(res), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"\n[ALL DONE] Saved FULL V2 Ablations + Pareto + 4-Lab LOLO + Multi-Seed XAI -> {out_p} (elapsed {res['total_elapsed_s']}s)")
    print("HW Telemetry:", res["hw_telemetry"])


if __name__ == "__main__":
    main()
