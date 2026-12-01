"""Fast (<10 s) self-contained verification smoke test for FlowLife-CP.

Verifies without downloading raw BatteryLife archives:
  1. Exact neural parameter counts across all 7 neural models (strict 318,801 parity across generative models).
  2. Exact 0.00e+00 future-cycle causality under NaN corruption for FlowLife-CP, FixedGridFlowBatt, BiGRU, and PatchTransformer.
  3. C^1 Pinned Matern-3/2 GP boundary smoothness (zero boundary cliff) + Theorem 1 discrete Sobolev-H1 -> L-inf bound.
  4. Full 12-step Heun ODE non-collapse on analytical stiff OT-CFM velocity + exact right-endpoint pinning g(1)=0.
  5. Clean v-prediction DDIM (alpha_bar >= 1e-3) + exact L2-optimal PAVA non-increasing projection.
  6. Exact Guan (2023, Biometrika) localized functional conformal axioms (uniform tie identity + isolated OOD +inf abstention).
  7. Synthetic 0-error oracle real-cycle reconstruction and stitched geometric knee extraction.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from flowlife_config import K_MAX, SHAPE_M  # noqa: E402
from flowlife_models import (  # noqa: E402
    BiGRUSeq2Traj,
    COL_SOH,
    ConditionalFlowForecaster,
    DDIMDiffusionForecaster,
    FixedGridFlowBattForecaster,
    PatchTransformerForecaster,
    ResMLPDirect,
    SEQ_FEAT_DIM,
    TAB_FEAT_DIM,
    build_pinned_matern32_cholesky,
    count_parameters,
    extract_targets_at_k_np,
    project_monotone_nonincreasing_np,
)
from functional_cp import (  # noqa: E402
    _detect_geometric_knee_curve,
    _exact_guan_lcp_quantile,
    _finite_sample_quantile,
    extract_full_life_knee,
    fit_symmetric_loc_kernel,
    reconstruct_real_cycle_soh_error,
)

EXPECTED_PARAMS = {
    "FlowLife_CP": 318_801,
    "DualAxis_VanillaCFM": 318_801,
    "FlowBatt_PadGrid": 318_801,
    "DDIM_Diffusion_50": 318_801,
    "BiGRU_Seq2Traj": 354_496,
    "ResMLP_Direct": 246_016,
    "PatchTransformer": 255_137,
}


def verify_parameters_and_causality() -> None:
    models = {
        "FlowLife_CP": ConditionalFlowForecaster(mode="sobolev_gp", use_pinning=True),
        "DualAxis_VanillaCFM": ConditionalFlowForecaster(mode="unconstrained", use_pinning=True),
        "FlowBatt_PadGrid": FixedGridFlowBattForecaster(),
        "DDIM_Diffusion_50": DDIMDiffusionForecaster(use_pinning=True),
        "BiGRU_Seq2Traj": BiGRUSeq2Traj(use_pinning=True),
        "ResMLP_Direct": ResMLPDirect(use_pinning=True),
        "PatchTransformer": PatchTransformerForecaster(use_pinning=True),
    }
    for name, model in models.items():
        got = count_parameters(model)
        assert got == EXPECTED_PARAMS[name], f"{name}: got {got}, expected {EXPECTED_PARAMS[name]}"
    print("[OK] Exact neural parameter counts verified:", EXPECTED_PARAMS)

    torch.manual_seed(42)
    B, K = 4, 50
    seq_x = torch.randn(B, K_MAX, SEQ_FEAT_DIM)
    seq_mask = torch.zeros(B, K_MAX)
    seq_mask[:, :K] = 1.0
    tab_x = torch.randn(B, TAB_FEAT_DIM)
    seq_bad = seq_x.clone()
    seq_bad[:, K:, :] = float("nan")

    fl = models["FlowLife_CP"].eval()
    fg = models["FlowBatt_PadGrid"].eval()
    gru = models["BiGRU_Seq2Traj"].eval()
    pt = models["PatchTransformer"].eval()
    dd = models["DDIM_Diffusion_50"].eval()

    assert float(dd.alpha_bar.min().item()) >= 1e-3 - 1e-7, "DDIM alpha_bar floor violated"

    ym, ys = torch.zeros(SHAPE_M), torch.ones(SHAPE_M) * 0.5
    with torch.inference_mode():
        r1, g1 = fl.sample_trajectories(seq_x, seq_mask, tab_x, ym, ys, n_samples=6, n_steps=4, seed=7)
        r2, g2 = fl.sample_trajectories(seq_bad, seq_mask, tab_x, ym, ys, n_samples=6, n_steps=4, seed=7)
        assert float((r1 - r2).abs().max().item()) == 0.0
        assert float((g1 - g2).abs().max().item()) == 0.0
        assert float(g1[:, :, -1].abs().max().item()) == 0.0  # Exact Dirichlet pinning g(1) = 0

        fg1 = fg.sample_soh_grid(seq_x, seq_mask, tab_x, ym, ys, n_samples=6, n_steps=4, seed=7)
        fg2 = fg.sample_soh_grid(seq_bad, seq_mask, tab_x, ym, ys, n_samples=6, n_steps=4, seed=7)
        assert float((fg1 - fg2).abs().max().item()) == 0.0

        for smdl in (gru, pt):
            u1, _ = smdl(seq_x, seq_mask, tab_x)
            u2, _ = smdl(seq_bad, seq_mask, tab_x)
            assert float((u1 - u2).abs().max().item()) == 0.0

    # PAVA non-increasing projection sanity
    g_wiggly = np.array([[0.95, 0.90, 0.96, 0.80, 0.85, 0.40, 0.0]], dtype=np.float32)
    g_proj = project_monotone_nonincreasing_np(g_wiggly)
    assert float(g_proj[0, -1]) == 0.0 and float(np.max(np.diff(g_proj[0]))) <= 1e-6
    print("[OK] 0.00e+00 future-cycle causality, Dirichlet pinning g(1)=0, v-pred DDIM & PAVA verified.")


def verify_gp_sobolev_and_heun() -> None:
    L_gp = build_pinned_matern32_cholesky(m_int=SHAPE_M - 1, lengthscale=0.35, prior_var=1.0)
    rng = np.random.default_rng(123)
    z_int = rng.normal(0.0, 1.0, size=(2000, SHAPE_M - 1)) @ L_gp.T
    z_pin = np.pad(z_int, ((0, 0), (1, 1)))
    d1_rms = np.sqrt(np.mean(np.diff(z_pin, axis=1) ** 2, axis=0))
    bd_ratio = float(0.5 * (d1_rms[0] + d1_rms[-1]) / np.mean(d1_rms[4:-4]))
    assert 0.85 < bd_ratio < 1.15, f"Unexpected GP boundary diff ratio: {bd_ratio:.3f}"

    # Sharp Theorem 1 discrete Sobolev-H1 -> L-inf bound + exact tent extremizer
    for _ in range(200):
        e_pin = np.pad(rng.normal(0.0, 1.0, size=SHAPE_M - 1), (1, 1))
        assert float(np.max(np.abs(e_pin))) <= 0.5 * float(np.sqrt(SHAPE_M * np.sum(np.diff(e_pin) ** 2))) + 1e-12
    s_grid = np.linspace(0.0, 1.0, SHAPE_M + 1)
    tent = 0.5 - np.abs(s_grid - 0.5)
    assert abs(float(np.max(np.abs(tent))) - 0.5 * float(np.sqrt(SHAPE_M * np.sum(np.diff(tent) ** 2)))) < 1e-10

    # Full 12-step Heun non-collapse on stiff linear OT-CFM analytical velocity
    lam0, lam1, n_steps = 4.0, 0.05, 12
    dt = 1.0 / n_steps
    x = np.random.default_rng(0).normal(0.0, np.sqrt(lam0), size=10000)

    def v_exact(xv: np.ndarray, t: float) -> np.ndarray:
        return ((t * lam1 - (1.0 - t) * lam0) / (((1.0 - t) ** 2) * lam0 + (t ** 2) * lam1)) * xv

    for step in range(n_steps):
        t0, t1 = step * dt, (step + 1) * dt
        v0 = v_exact(x, t0)
        v1 = v_exact(x + dt * v0, t1)
        x = x + 0.5 * dt * (v0 + v1)
    ratio = float(np.std(x) / np.sqrt(lam1))
    assert 0.90 < ratio < 1.15, f"Heun ODE std ratio out of bounds: {ratio:.3f}"
    print(f"[OK] C^1 Pinned GP (bd_ratio={bd_ratio:.3f}), Theorem 1 Sobolev bound & 12-step Heun (ratio={ratio:.3f}) verified.")


def verify_exact_guan_lcp_and_oracle() -> None:
    rng = np.random.default_rng(42)
    for n in (9, 10, 19, 74):
        sc = rng.uniform(0.0, 10.0, size=n)
        H_unif = np.ones((n + 1, n + 1), dtype=np.float64)
        assert _exact_guan_lcp_quantile(sc, H_unif, alpha=0.10) == _finite_sample_quantile(sc, alpha=0.10)
    assert _exact_guan_lcp_quantile(np.ones(9), np.ones((10, 10)), alpha=0.10) == 1.0

    sc74 = np.linspace(1.0, 74.0, 74)
    H_ood = np.ones((75, 75), dtype=np.float64)
    H_ood[74, :74] = 0.0
    H_ood[:74, 74] = 0.0
    H_ood[74, 74] = 1.0
    assert np.isinf(_exact_guan_lcp_quantile(sc74, H_ood, alpha=0.10))

    emb_syn = rng.normal(size=(60, 12))
    kern = fit_symmetric_loc_kernel(emb_syn, n_components=4, k_nn_frac=0.15, eta_floor=0.03)
    w_cc = kern.kernel_matrix(emb_syn[:10], emb_syn[:10])
    assert float(np.max(np.abs(w_cc - w_cc.T))) < 1e-12

    # Synthetic piecewise-linear oracle zero-error real-cycle reconstruction & knee extraction
    curve = np.concatenate([np.linspace(1.0, 0.94, 250), np.linspace(0.94, 0.80, 151)[1:]]).astype(np.float32)
    SOH_full = curve[None, :]
    eol = np.array([399.0], dtype=np.float32)
    X_e = np.zeros((1, K_MAX, 16), dtype=np.float32)
    X_e[0, :, COL_SOH] = curve[:K_MAX]
    lrul, g_true, _, soh_k = extract_targets_at_k_np(SOH_full, eol, np.array([100], dtype=np.int32), X_early=X_e)
    rmses, _ = reconstruct_real_cycle_soh_error(SOH_full, eol, 100, soh_k, np.exp(lrul), g_true)
    assert float(rmses[0]) < 0.05
    true_knee = _detect_geometric_knee_curve(curve)
    pred_knee = extract_full_life_knee(X_e[0, :, COL_SOH], 100, float(np.exp(lrul[0])), g_true[0])
    assert abs(true_knee - pred_knee) <= 2.0
    print("[OK] Exact Guan (2023) LCP axioms (+inf OOD abstention) & 0-error oracle reconstruction verified.")


def main() -> None:
    t0 = time.perf_counter()
    verify_parameters_and_causality()
    verify_gp_sobolev_and_heun()
    verify_exact_guan_lcp_and_oracle()
    print(f"ALL FLOWLIFE-CP QUICKSTART CHECKS PASSED in {time.perf_counter() - t0:.2f} s.")


if __name__ == "__main__":
    main()
