"""Functional Simultaneous Supremum Conformal Tubes (Global Theorem 2 & Exact Guan 2023 Theorem 2'),
Real-Cycle Bonferroni Union Envelopes (Remark 1), Native Fixed-Grid Real-Cycle CP,
Probabilistic Scoring Rules (CRPS / Energy Score), Exact Real-Cycle SOH Alignment,
Cluster-Level Paired Bootstrap, and Corrected Repeated-CV Nadeau-Bengio Inference for idea007 (FlowLife-CP V2).

Zero-Leakage & Mathematical Rigor Guarantees (V2 Upgraded):
  - Functional Sup-CP quantiles fitted EXCLUSIVELY on untouched `cal_cp` cells (zero ES double-dipping).
  - Exact Guan (2023, Biometrika, Theorem 2.1) left-limit localized CDF theta_i(v) = F_i(V_i^-) with exact tie
    handling and ZERO silent `inf -> s_max` clamping.
  - Exact 0-indexed k-NN bandwidth `k_use = min(max(k_nn - 1, 0), n_tr - 1)` matching Eq. (14) d_(k_nn) identically.
  - Real-cycle conformal diagnostics evaluate BOTH naive median-RUL mapping AND exact Remark 1 (alpha/2, alpha/2)
    Bonferroni union envelopes, plus native real-cycle Sup-CP/LCP for `FlowBatt_PadGrid`.
  - Statistical inference supports cluster-level paired bootstrap (resampling protocol/replicate groups in GroupKFold)
    and corrected Nadeau-Bengio (2003) / Bouckaert-Frank (2004) t-tests with exact 4-way ratio n_te/n_tr = 0.20/0.48.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.ndimage import median_filter
from scipy.stats import norm
from scipy.stats import t as t_dist

from flowlife_config import EOL_THRESH, SHAPE_M


def _finite_sample_quantile(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    if n == 0:
        return float("inf")
    k_1based = int(np.ceil((1.0 - alpha) * (n + 1)))
    if k_1based > n:
        return float("inf")
    s_sorted = np.sort(scores)
    return float(s_sorted[max(k_1based - 1, 0)])


def _exact_guan_lcp_quantile(scores_cal: np.ndarray, H_full: np.ndarray, alpha: float = 0.10) -> float:
    """Exact Guan (2023, Biometrika, Theorem 2.1 / Eq. 5-8) Localized Conformal Prediction (LCP).

    Uses the EXACT left-limit localized CDF theta_i(v) = sum_j P_{ij} * 1{V_j < V_i} (excluding self-mass P_{ii}!)
    with exact tie handling and ZERO silent clamping.
    """
    n = len(scores_cal)
    if n == 0:
        return float("inf")
    P = H_full / np.clip(H_full.sum(axis=1, keepdims=True), 1e-12, None)
    need = int(np.ceil((1.0 - alpha) * (n + 1)))
    if need > n:
        return float("inf")

    u_vals = np.unique(scores_cal)
    mask_lt = scores_cal[None, :] < scores_cal[:, None]
    base_cal = np.sum(P[:n, :n] * mask_lt, axis=1)
    p_cal_test = P[:n, n]
    p_test_cal = P[n, :n]

    for u in u_vals:
        theta_cal = base_cal + p_cal_test * (u < scores_cal)
        theta_test = float(np.sum(p_test_cal * (scores_cal <= u)))
        if int(np.sum(theta_cal < theta_test - 1e-12)) >= need:
            return float(u)
    return float("inf")


def _detect_geometric_knee_curve(soh_to_eol: np.ndarray) -> float:
    """EXACT same pure-geometric max perpendicular chord distance detector used in step1 for ground-truth knee."""
    n = len(soh_to_eol)
    if n < 10:
        return float(n // 2)
    sm = median_filter(soh_to_eol.astype(np.float64), size=min(7, n if n % 2 == 1 else n - 1), mode="nearest")
    x = np.linspace(0.0, 1.0, n, dtype=np.float64)
    y0, y1 = float(sm[0]), float(sm[-1])
    y_norm = (sm - y1) / max(abs(y0 - y1), 1e-4)
    diff = y_norm - (1.0 - x)
    lo = max(1, int(0.10 * n))
    hi = max(lo + 1, int(0.92 * n))
    return float(lo + int(np.argmax(diff[lo:hi])))


def extract_full_life_knee(soh_obs_k: np.ndarray, k_cut: int, rul: float, g_curve: np.ndarray) -> float:
    """Stitch causally observed SOH[0..K-1] with predicted [K..EOL] and run exact ground-truth knee detector!"""
    rul_h = max(float(rul), 5.0)
    eol_hat = int(round((k_cut - 1) + rul_h))
    soh_k = float(soh_obs_k[k_cut - 1])
    denom = max(soh_k - EOL_THRESH, 0.015)
    g_ext = np.concatenate([[1.0], g_curve.astype(np.float64)])
    s_ext = np.linspace(0.0, 1.0, len(g_ext), dtype=np.float64)
    soh_knots = EOL_THRESH + denom * g_ext
    c_knots = float(k_cut - 1) + s_ext * rul_h

    c_fut = np.arange(k_cut, eol_hat + 1, dtype=np.float64)
    if len(c_fut) > 0:
        soh_fut = np.interp(c_fut, c_knots, soh_knots)
        full_curve = np.concatenate([soh_obs_k[:k_cut].astype(np.float64), soh_fut])
    else:
        full_curve = soh_obs_k[:k_cut].astype(np.float64)
    return _detect_geometric_knee_curve(full_curve)


def reconstruct_real_cycle_soh_error(
    SOH_full: np.ndarray,
    eol_cycle: np.ndarray,
    k_cut: int,
    soh_k: np.ndarray,
    rul_pred: np.ndarray,
    g_pred: np.ndarray,
    censor_at_eol: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate reconstructed real-cycle SOH(c) for exact c in [K .. floor(true_EOL)].

    Uses exact 0-based alignment: true RUL = eol_cycle - (k_cut - 1).
    When `censor_at_eol=True`, clips post-predicted-EOL trajectories at EOL_THRESH (0.80) identically for all models.
    """
    N = len(SOH_full)
    s_ext = np.linspace(0.0, 1.0, SHAPE_M + 1, dtype=np.float64)
    rmses = np.zeros(N, dtype=np.float64)
    maes = np.zeros(N, dtype=np.float64)

    for i in range(N):
        row = SOH_full[i]
        n_v = int(np.sum(np.isfinite(row)))
        eol_i = min(int(np.floor(eol_cycle[i])), n_v - 1)
        c_true = np.arange(k_cut, eol_i + 1, dtype=np.float64)
        if len(c_true) == 0:
            continue
        y_true = row[k_cut : eol_i + 1].astype(np.float64)

        rul_h = max(float(rul_pred[i]), 5.0)
        g_ext = np.concatenate([[1.0], g_pred[i].astype(np.float64)])
        soh_knots = EOL_THRESH + max(float(soh_k[i]) - EOL_THRESH, 0.015) * g_ext
        c_knots = float(k_cut - 1) + s_ext * rul_h

        y_hat = np.interp(c_true, c_knots, soh_knots)
        past = c_true > c_knots[-1]
        if np.any(past):
            if censor_at_eol:
                y_hat[past] = EOL_THRESH
            else:
                slope_end = (soh_knots[-1] - soh_knots[-5]) / max(c_knots[-1] - c_knots[-5], 1.0)
                slope_end = float(np.clip(slope_end, -0.005, -2e-4))
                y_hat[past] = np.clip(soh_knots[-1] + slope_end * (c_true[past] - c_knots[-1]), 0.45, 1.05)

        err_pp = (y_true - y_hat) * 100.0
        rmses[i] = float(np.sqrt(np.mean(err_pp ** 2)))
        maes[i] = float(np.mean(np.abs(err_pp)))
    return rmses, maes


def crps_ensemble_1d(y_true: np.ndarray, samples: np.ndarray) -> np.ndarray:
    """Unbiased exact ensemble CRPS (Gneiting & Raftery 2007): y_true [N], samples [N, S] -> [N]."""
    N, S = samples.shape
    term1 = np.mean(np.abs(samples - y_true[:, None]), axis=1)
    if S <= 1:
        return term1
    s_sorted = np.sort(samples, axis=1)
    weights = (2 * np.arange(S, dtype=np.float64) - S + 1)[None, :]
    pair_sum = 2.0 * np.sum(weights * s_sorted, axis=1)
    term2 = pair_sum / (2.0 * S * (S - 1))
    return term1 - term2


def crps_gaussian_1d(y_true: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Closed-form exact Gaussian CRPS for deterministic-mean + heteroscedastic-sigma baselines!"""
    sig = np.clip(sigma, 1e-5, None)
    z = (y_true - mu) / sig
    return sig * (z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / np.sqrt(np.pi))


def energy_score_ensemble(y_true: np.ndarray, samples: np.ndarray) -> np.ndarray:
    """Strictly proper multivariate Energy Score for full trajectory distributions: y_true [N, M], samples [N, S, M]."""
    N, S, M = samples.shape
    term1 = np.mean(np.linalg.norm(samples - y_true[:, None, :], axis=-1), axis=1)
    if S <= 1:
        return term1
    diff = samples[:, :, None, :] - samples[:, None, :, :]
    dists = np.linalg.norm(diff, axis=-1)
    term2 = np.sum(dists, axis=(1, 2)) / (2.0 * S * (S - 1))
    return term1 - term2


@dataclass
class SymmetricLocKernel:
    """Strictly symmetric self-tuning similarity kernel fitted EXCLUSIVELY on `train` covariates (zero leakage!)."""

    mean: np.ndarray
    std: np.ndarray
    proj: np.ndarray  # [D_in, D_pca]
    train_z: np.ndarray  # [N_tr, D_pca]
    k_nn: int
    eta_floor: float
    global_scale: float

    def transform(self, emb: np.ndarray) -> np.ndarray:
        x = (emb.astype(np.float64) - self.mean) / self.std
        x = np.clip(x, -10.0, 10.0)
        z = x @ self.proj
        norms = np.linalg.norm(z, axis=1, keepdims=True)
        return z / np.clip(norms, 1e-6, None)

    def local_sigma(self, z: np.ndarray) -> np.ndarray:
        diff = z[:, None, :] - self.train_z[None, :, :]
        d2 = np.sum(diff ** 2, axis=-1)
        d = np.sqrt(np.maximum(d2, 0.0))
        # Exact 0-indexed k_nn-th nearest neighbor distance d_(k_nn) matching Eq. (14)!
        k_use = min(max(self.k_nn - 1, 0), d.shape[1] - 1)
        part = np.partition(d, k_use, axis=1)[:, k_use]
        return np.clip(part, 0.08 * self.global_scale, 3.0 * self.global_scale)

    def kernel_matrix(self, emb_a: np.ndarray, emb_b: np.ndarray) -> np.ndarray:
        """Strictly symmetric bounded similarity kernel K(a, b) in [eta_floor, 1.0], K(x, x) == 1.0."""
        za = self.transform(emb_a)
        zb = self.transform(emb_b)
        sa = self.local_sigma(za)
        sb = self.local_sigma(zb)
        diff = za[:, None, :] - zb[None, :, :]
        d2 = np.sum(diff ** 2, axis=-1)
        denom = 2.0 * sa[:, None] * sb[None, :]
        k_rbf = np.exp(-d2 / np.clip(denom, 1e-6, None))
        return (1.0 - self.eta_floor) * k_rbf + self.eta_floor


def fit_symmetric_loc_kernel(
    train_emb: np.ndarray,
    n_components: int = 8,
    k_nn_frac: float = 0.08,
    eta_floor: float = 0.03,
) -> SymmetricLocKernel:
    """Fit PCA projection + self-tuning k-NN covariate scale strictly on `train` covariates (ZERO labels!)."""
    X = train_emb.astype(np.float64)
    mu = np.mean(X, axis=0)
    sd_raw = np.std(X, axis=0)
    sd = np.where(sd_raw < 1e-6, 1.0, np.clip(sd_raw, 1e-5, None))
    Xn = np.clip((X - mu) / sd, -10.0, 10.0)
    _, _, vt = np.linalg.svd(Xn, full_matrices=False)
    d_use = min(n_components, vt.shape[0])
    proj = vt[:d_use].T
    z_tr = Xn @ proj
    z_tr = z_tr / np.clip(np.linalg.norm(z_tr, axis=1, keepdims=True), 1e-6, None)
    diff = z_tr[:, None, :] - z_tr[None, :, :]
    dists = np.sqrt(np.maximum(np.sum(diff ** 2, axis=-1), 0.0))
    tri = dists[np.triu_indices(len(z_tr), k=1)]
    g_scale = float(np.median(tri)) if len(tri) > 0 else 1.0
    k_nn = max(8, int(round(k_nn_frac * len(z_tr))))
    return SymmetricLocKernel(
        mean=mu, std=sd, proj=proj, train_z=z_tr, k_nn=k_nn, eta_floor=eta_floor, global_scale=max(g_scale, 0.1)
    )


@dataclass
class FunctionalConformalResult:
    q_hat: np.ndarray
    joint_picp: float
    marginal_picp: float
    mpiw_pp: float
    winkler_joint_pp: float
    per_cell_covered: np.ndarray
    per_cell_width_pp: np.ndarray
    per_cell_winkler_pp: np.ndarray
    mean_ess: float = 0.0
    inf_rate: float = 0.0


def evaluate_functional_conformal(
    soh_cal_true: np.ndarray,
    soh_cal_pred: np.ndarray,
    soh_cal_sig: np.ndarray,
    soh_te_true: np.ndarray,
    soh_te_pred: np.ndarray,
    soh_te_sig: np.ndarray,
    alpha: float = 0.10,
    mode: str = "sup_cp",
    mc_lower_te: Optional[np.ndarray] = None,
    mc_upper_te: Optional[np.ndarray] = None,
    interior_only: bool = True,
    loc_weights_te_cal: Optional[np.ndarray] = None,
    loc_weights_cal_cal: Optional[np.ndarray] = None,
) -> FunctionalConformalResult:
    """Stage-2 Functional Conformal Tube Evaluation in SOH percentage points (0..100).

    ZERO silent `inf` clamping: infinite thresholds are preserved honestly (covered=1, width=inf, reported in `inf_rate`).
    """
    sl = slice(0, soh_cal_true.shape[1] - 1) if (interior_only and soh_cal_true.shape[1] > 1) else slice(None)
    ct, cp, cs = soh_cal_true[:, sl], soh_cal_pred[:, sl], soh_cal_sig[:, sl]
    tt, tp, ts = soh_te_true[:, sl], soh_te_pred[:, sl], soh_te_sig[:, sl]
    M = ct.shape[1]
    mean_ess = float(len(ct))

    if mode == "mc_raw":
        assert mc_lower_te is not None and mc_upper_te is not None
        lower = mc_lower_te[:, sl] * 100.0
        upper = mc_upper_te[:, sl] * 100.0
        q_hat = np.array([1.0], dtype=np.float64)
        inf_rate = 0.0
    else:
        sig_c = np.ones_like(cs) if mode == "const_sup_cp" else np.clip(cs, 2e-3, None)
        sig_t = np.ones_like(ts) if mode == "const_sup_cp" else np.clip(ts, 2e-3, None)
        if mode in ("sup_cp", "const_sup_cp"):
            scores = np.max(np.abs(ct - cp) / sig_c, axis=1)
            q = _finite_sample_quantile(scores, alpha)
            q_hat = np.array([q], dtype=np.float64)
            hw = q * sig_t
            inf_rate = 0.0 if np.isfinite(q) else 1.0
        elif mode == "guan_lcp":
            assert loc_weights_te_cal is not None and loc_weights_cal_cal is not None
            scores = np.max(np.abs(ct - cp) / sig_c, axis=1)
            n_cal = len(ct)
            q_vec = np.zeros(len(tt), dtype=np.float64)
            ess_list = []
            H_aug = np.ones((n_cal + 1, n_cal + 1), dtype=np.float64)
            H_aug[:n_cal, :n_cal] = loc_weights_cal_cal
            for i in range(len(tt)):
                wi = loc_weights_te_cal[i].astype(np.float64)
                H_aug[n_cal, :n_cal] = wi
                H_aug[:n_cal, n_cal] = wi
                H_aug[n_cal, n_cal] = 1.0
                q_vec[i] = _exact_guan_lcp_quantile(scores, H_aug, alpha=alpha)
                w_norm = wi / max(float(np.sum(wi)), 1e-12)
                ess_list.append(1.0 / max(float(np.sum(w_norm ** 2)), 1e-12))
            q_hat = q_vec
            mean_ess = float(np.mean(ess_list))
            inf_rate = float(np.mean(~np.isfinite(q_vec)))
            hw = q_vec[:, None] * sig_t
        elif mode in ("marginal_cp", "bonferroni_cp"):
            a_m = alpha if mode == "marginal_cp" else (alpha / float(M))
            q_arr = np.zeros(M, dtype=np.float64)
            for m in range(M):
                sc = np.abs(ct[:, m] - cp[:, m]) / sig_c[:, m]
                q_arr[m] = _finite_sample_quantile(sc, a_m)
            q_hat = q_arr
            inf_rate = float(np.mean(~np.isfinite(q_arr)))
            hw = q_arr[None, :] * sig_t
        else:
            raise ValueError(f"Unknown functional conformal mode: {mode}")
        lower = (tp - hw) * 100.0
        upper = (tp + hw) * 100.0

    y_pp = tt * 100.0
    inside = (y_pp >= lower) & (y_pp <= upper)
    cov_traj = np.all(inside, axis=1).astype(np.float64)
    marg_picp = float(np.mean(inside))
    w_mat = upper - lower
    cell_w = np.mean(w_mat, axis=1)
    max_viol = np.max(np.maximum(lower - y_pp, 0.0) + np.maximum(y_pp - upper, 0.0), axis=1)
    cell_wink = cell_w + (2.0 / alpha) * max_viol
    fin_w = cell_w[np.isfinite(cell_w)]
    fin_wk = cell_wink[np.isfinite(cell_wink)]

    return FunctionalConformalResult(
        q_hat=q_hat,
        joint_picp=float(np.mean(cov_traj)),
        marginal_picp=marg_picp,
        mpiw_pp=float(np.mean(fin_w)) if len(fin_w) > 0 else float("inf"),
        winkler_joint_pp=float(np.mean(fin_wk)) if len(fin_wk) > 0 else float("inf"),
        per_cell_covered=cov_traj,
        per_cell_width_pp=cell_w,
        per_cell_winkler_pp=cell_wink,
        mean_ess=mean_ess,
        inf_rate=inf_rate,
    )


def evaluate_rul_conformal(
    log_rul_cal_true: np.ndarray,
    log_rul_cal_pred: np.ndarray,
    log_rul_cal_sig: np.ndarray,
    rul_te_true: np.ndarray,
    log_rul_te_pred: np.ndarray,
    log_rul_te_sig: np.ndarray,
    alpha: float = 0.10,
    loc_weights_te_cal: Optional[np.ndarray] = None,
    loc_weights_cal_cal: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray | float]:
    """Split or Exact Guan 2023 Localized conformal prediction intervals on log-RUL (returns per-cell arrays!)."""
    sc = np.abs(log_rul_cal_true - log_rul_cal_pred) / np.clip(log_rul_cal_sig, 1e-2, None)
    sig_t = np.clip(log_rul_te_sig, 1e-2, None)
    if loc_weights_te_cal is None:
        q = _finite_sample_quantile(sc, alpha)
        hw = np.full(len(rul_te_true), q, dtype=np.float64) * sig_t
    else:
        assert loc_weights_cal_cal is not None
        n_cal = len(sc)
        q_vec = np.zeros(len(rul_te_true), dtype=np.float64)
        H_aug = np.ones((n_cal + 1, n_cal + 1), dtype=np.float64)
        H_aug[:n_cal, :n_cal] = loc_weights_cal_cal
        for i in range(len(rul_te_true)):
            wi = loc_weights_te_cal[i].astype(np.float64)
            H_aug[n_cal, :n_cal] = wi
            H_aug[:n_cal, n_cal] = wi
            H_aug[n_cal, n_cal] = 1.0
            q_vec[i] = _exact_guan_lcp_quantile(sc, H_aug, alpha=alpha)
        hw = q_vec * sig_t

    # Preserve exact +inf when conformal threshold is infinite, while guarding finite exponent overflow!
    fin = np.isfinite(hw)
    lo_cyc = np.zeros(len(rul_te_true), dtype=np.float64)
    hi_cyc = np.full(len(rul_te_true), float("inf"), dtype=np.float64)
    if np.any(fin):
        lo_cyc[fin] = np.exp(np.clip(log_rul_te_pred[fin] - hw[fin], -5.0, 12.0))
        hi_cyc[fin] = np.exp(np.clip(log_rul_te_pred[fin] + hw[fin], -5.0, 12.0))
    cov = ((rul_te_true >= lo_cyc) & (rul_te_true <= hi_cyc)).astype(np.float64)
    width = hi_cyc - lo_cyc
    return {"per_cell_cov": cov, "per_cell_width": width, "lo_cyc": lo_cyc, "hi_cyc": hi_cyc, "inf_rate": float(np.mean(~fin))}


def evaluate_rul_mc_raw(rul_te_true: np.ndarray, rul_te_samples: np.ndarray, alpha: float = 0.10) -> Dict[str, np.ndarray | float]:
    """Raw uncalibrated Monte Carlo [alpha/2, 1-alpha/2] RUL prediction intervals for published MC baselines."""
    lo_cyc = np.quantile(rul_te_samples, alpha / 2.0, axis=1)
    hi_cyc = np.quantile(rul_te_samples, 1.0 - alpha / 2.0, axis=1)
    cov = ((rul_te_true >= lo_cyc) & (rul_te_true <= hi_cyc)).astype(np.float64)
    width = hi_cyc - lo_cyc
    return {"per_cell_cov": cov, "per_cell_width": width, "lo_cyc": lo_cyc, "hi_cyc": hi_cyc, "inf_rate": 0.0}


def evaluate_real_cycle_bonferroni_envelope(
    SOH_full: np.ndarray,
    eol_cycle: np.ndarray,
    k_cut: int,
    cal_soh_k: np.ndarray,
    cal_lrul_true: np.ndarray,
    cal_g_true: np.ndarray,
    cal_lrul_pred: np.ndarray,
    cal_lrul_sig: np.ndarray,
    cal_g_pred: np.ndarray,
    cal_g_sig: np.ndarray,
    te_soh_k: np.ndarray,
    te_lrul_pred: np.ndarray,
    te_lrul_sig: np.ndarray,
    te_g_pred: np.ndarray,
    te_g_sig: np.ndarray,
    alpha: float = 0.10,
    n_rul_grid: int = 21,
) -> Dict[str, np.ndarray]:
    """Evaluate BOTH:
      1. Naive median-RUL mapped s-space tube in real-cycle space (quantifying why RUL uncertainty cannot be ignored),
      2. Exact Remark 1 (alpha/2, alpha/2) Bonferroni union envelope across [L_RUL, U_RUL] x [l_g(s), u_g(s)]
         achieving finite-sample >= (1 - alpha) real-cycle simultaneous coverage!
    Evaluated over c in [k_cut .. floor(true_EOL)] with exact 0-based alignment.
    """
    N = len(SOH_full)
    s_ext = np.linspace(0.0, 1.0, SHAPE_M + 1, dtype=np.float64)

    cal_denom = np.clip(cal_soh_k - EOL_THRESH, 0.015, None)[:, None]
    te_denom = np.clip(te_soh_k - EOL_THRESH, 0.015, None)[:, None]
    cal_soh_t = EOL_THRESH + cal_denom * cal_g_true
    cal_soh_p = EOL_THRESH + cal_denom * cal_g_pred
    cal_soh_s = cal_denom * cal_g_sig
    te_soh_p = EOL_THRESH + te_denom * te_g_pred
    te_soh_s = te_denom * te_g_sig

    # 1. Standard alpha=0.10 global Sup-CP (for naive median-RUL mapping check)
    sc_g10 = np.max(np.abs(cal_soh_t[:, :-1] - cal_soh_p[:, :-1]) / np.clip(cal_soh_s[:, :-1], 2e-3, None), axis=1)
    q_g10 = _finite_sample_quantile(sc_g10, alpha)

    # 2. Remark 1 Bonferroni split: alpha/2 for RUL + alpha/2 for shape tube
    a_half = 0.5 * alpha
    q_g05 = _finite_sample_quantile(sc_g10, a_half)
    sc_r = np.abs(cal_lrul_true - cal_lrul_pred) / np.clip(cal_lrul_sig, 1e-2, None)
    q_r05 = _finite_sample_quantile(sc_r, a_half)

    sig_t_g = np.clip(te_soh_s[:, :-1], 2e-3, None)
    sig_t_r = np.clip(te_lrul_sig, 1e-2, None)

    naive_cov = np.zeros(N, dtype=np.float64)
    bonf_cov = np.zeros(N, dtype=np.float64)
    bonf_w_pp = np.zeros(N, dtype=np.float64)
    bonf_w_clip_pp = np.zeros(N, dtype=np.float64)

    for i in range(N):
        row = SOH_full[i]
        n_v = int(np.sum(np.isfinite(row)))
        eol_i = min(int(np.floor(eol_cycle[i])), n_v - 1)
        c_true = np.arange(k_cut, eol_i + 1, dtype=np.float64)
        if len(c_true) == 0:
            naive_cov[i] = 1.0
            bonf_cov[i] = 1.0
            continue
        # Evaluate on interior real cycles up to eol_i (aligned with interior_only s-grid!)
        y_true = row[k_cut : eol_i + 1].astype(np.float64)
        sk = float(te_soh_k[i])

        # --- Naive median-RUL mapped tube ---
        rul_med = max(float(np.exp(np.clip(te_lrul_pred[i], -5.0, 12.0))), 5.0)
        if np.isfinite(q_g10):
            lo_knots = np.concatenate([[sk], te_soh_p[i, :-1] - q_g10 * sig_t_g[i], [EOL_THRESH]])
            hi_knots = np.concatenate([[sk], te_soh_p[i, :-1] + q_g10 * sig_t_g[i], [EOL_THRESH]])
            c_knots = float(k_cut - 1) + s_ext * rul_med
            lo_c = np.interp(c_true, c_knots, lo_knots)
            hi_c = np.interp(c_true, c_knots, hi_knots)
            # Cycles beyond median predicted EOL are uncovered if curve hasn't reached EOL yet (or extrapolated)
            in_b = (y_true >= lo_c - 1e-9) & (y_true <= hi_c + 1e-9) & (c_true <= c_knots[-1] + 1.0)
            naive_cov[i] = float(np.all(in_b))
        else:
            naive_cov[i] = 1.0

        # --- Remark 1 exact Bonferroni union envelope ---
        if (not np.isfinite(q_g05)) or (not np.isfinite(q_r05)):
            bonf_cov[i] = 1.0
            bonf_w_pp[i] = float("inf")
            bonf_w_clip_pp[i] = float("inf")
            continue

        lo_g_knots = np.concatenate([[sk], te_soh_p[i, :-1] - q_g05 * sig_t_g[i], [EOL_THRESH]])
        hi_g_knots = np.concatenate([[sk], te_soh_p[i, :-1] + q_g05 * sig_t_g[i], [EOL_THRESH]])
        r_lo = max(float(np.exp(np.clip(te_lrul_pred[i] - q_r05 * sig_t_r[i], -5.0, 12.0))), 5.0)
        r_hi = max(float(np.exp(np.clip(te_lrul_pred[i] + q_r05 * sig_t_r[i], -5.0, 12.0))), r_lo + 1.0)

        # Union over R in [r_lo, r_hi] for all c in c_true (exact over valid s = (c - (k-1)) / R in [0, 1])
        r_grid = np.geomspace(r_lo, r_hi, n_rul_grid)
        env_lo = np.full(len(c_true), float("inf"), dtype=np.float64)
        env_hi = np.full(len(c_true), float("-inf"), dtype=np.float64)
        for rv in r_grid:
            s_c = (c_true - float(k_cut - 1)) / rv
            lo_v = np.interp(np.clip(s_c, 0.0, 1.0), s_ext, lo_g_knots)
            hi_v = np.interp(np.clip(s_c, 0.0, 1.0), s_ext, hi_g_knots)
            # For c > (k-1) + rv (past candidate EOL rv), curve has already crossed EOL_THRESH
            past_rv = s_c > 1.0
            if np.any(past_rv):
                lo_v[past_rv] = np.minimum(lo_v[past_rv], EOL_THRESH)
            env_lo = np.minimum(env_lo, lo_v)
            env_hi = np.maximum(env_hi, hi_v)

        # True cell is covered if true RUL <= r_hi AND every cycle lies inside union envelope
        true_rul = float(eol_cycle[i]) - float(k_cut - 1)
        cov_i = (true_rul >= r_lo - 1e-6) and (true_rul <= r_hi + 1e-6) and bool(np.all((y_true >= env_lo - 1e-9) & (y_true <= env_hi + 1e-9)))
        bonf_cov[i] = float(cov_i)
        bonf_w_pp[i] = float(np.mean((env_hi - env_lo) * 100.0))
        env_lo_clip = np.maximum(env_lo, EOL_THRESH)
        env_hi_clip = np.minimum(env_hi, max(sk + 0.05, 1.05))
        bonf_w_clip_pp[i] = float(np.mean(np.maximum(env_hi_clip - env_lo_clip, 0.0) * 100.0))

    return {
        "naive_rc_cov": naive_cov,
        "bonf_rc_cov": bonf_cov,
        "bonf_rc_mpiw_pp": bonf_w_pp,
        "bonf_rc_mpiw_clip_pp": bonf_w_clip_pp,
    }


def evaluate_native_fixed_grid_conformal(
    cal_soh_pad_true: np.ndarray,
    cal_soh_pad_samples: np.ndarray,
    te_soh_pad_true: np.ndarray,
    te_soh_pad_samples: np.ndarray,
    alpha: float = 0.10,
    loc_weights_te_cal: Optional[np.ndarray] = None,
    loc_weights_cal_cal: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Native real-cycle Functional Sup-CP & Guan-LCP directly on FlowBatt_PadGrid's fixed real-cycle grid!"""
    c_pred = np.median(cal_soh_pad_samples, axis=1)
    c_sig = np.clip(np.std(cal_soh_pad_samples, axis=1), 2e-3, None)
    t_pred = np.median(te_soh_pad_samples, axis=1)
    t_sig = np.clip(np.std(te_soh_pad_samples, axis=1), 2e-3, None)
    rg = evaluate_functional_conformal(
        cal_soh_pad_true, c_pred, c_sig, te_soh_pad_true, t_pred, t_sig,
        alpha=alpha, mode="sup_cp", interior_only=False,
    )
    out = {
        "native_glob_cov": rg.per_cell_covered,
        "native_glob_mpiw_pp": rg.per_cell_width_pp,
    }
    if loc_weights_te_cal is not None and loc_weights_cal_cal is not None:
        rl = evaluate_functional_conformal(
            cal_soh_pad_true, c_pred, c_sig, te_soh_pad_true, t_pred, t_sig,
            alpha=alpha, mode="guan_lcp", interior_only=False,
            loc_weights_te_cal=loc_weights_te_cal, loc_weights_cal_cal=loc_weights_cal_cal,
        )
        out["native_loc_cov"] = rl.per_cell_covered
        out["native_loc_mpiw_pp"] = rl.per_cell_width_pp
    return out


def paired_cluster_bootstrap_p(
    a: np.ndarray,
    b: np.ndarray,
    cluster_ids: Optional[np.ndarray] = None,
    n_boot: int = 10000,
    seed: int = 42,
) -> float:
    """Two-sided paired bootstrap p-value: cell-level if cluster_ids is None, cluster-level (resampling replicate groups) otherwise."""
    mask = np.isfinite(a) & np.isfinite(b)
    diff = (a[mask] - b[mask]).astype(np.float64)
    n = len(diff)
    if n < 5:
        return 1.0
    rng = np.random.default_rng(seed)
    if cluster_ids is None:
        idx = rng.integers(0, n, size=(n_boot, n))
        means = np.mean(diff[idx], axis=1)
    else:
        c_m = np.asarray(cluster_ids)[mask]
        u_c, inv = np.unique(c_m, return_inverse=True)
        n_cl = len(u_c)
        if n_cl < 5:
            return 1.0
        cl_sums = np.bincount(inv, weights=diff, minlength=n_cl).astype(np.float64)
        cl_cnts = np.bincount(inv, minlength=n_cl).astype(np.float64)
        idx = rng.integers(0, n_cl, size=(n_boot, n_cl))
        means = np.sum(cl_sums[idx], axis=1) / np.clip(np.sum(cl_cnts[idx], axis=1), 1.0, None)
    p_hi = (1.0 + float(np.sum(means >= 0.0))) / (n_boot + 1.0)
    p_lo = (1.0 + float(np.sum(means <= 0.0))) / (n_boot + 1.0)
    return min(1.0, 2.0 * min(p_hi, p_lo))


def nadeau_bengio_corrected_t_p(fold_diffs: np.ndarray, n_te_over_n_tr: float = 0.20 / 0.48) -> float:
    """Exact Nadeau-Bengio (2003) / Bouckaert-Frank (2004) corrected repeated k-fold paired t-test.

    For our 4-way split (train 48%, val_es 12%, cal_cp 20%, test 20%), n_te / n_tr = 0.20 / 0.48 = 0.4167!
    """
    d = np.asarray(fold_diffs, dtype=np.float64)
    d = d[np.isfinite(d)]
    m = len(d)
    if m < 3:
        return 1.0
    mu = float(np.mean(d))
    var = float(np.var(d, ddof=1))
    if var <= 1e-12:
        return 0.0 if abs(mu) > 1e-12 else 1.0
    se = float(np.sqrt((1.0 / m + float(n_te_over_n_tr)) * var))
    return float(2.0 * t_dist.sf(abs(mu) / max(se, 1e-12), df=m - 1))
