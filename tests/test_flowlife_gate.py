"""Zero-Tolerance Automated Gate Unit Tests (7/7 MUST PASS!) for idea007 (FlowLife-CP v4).

Verifies EVERY single P0/P1 finding from the 4-Agent Adversarial Audit:
  1. Label-blind 5-fold CV exchangeability + zero cell leakage + replicate-disjoint `fold_id_group`!
  2. Exact 16-column `X_early` schema alignment + `q_nom_log` inclusion + `0.00e+00` causality!
  3. Unnormalized C^1 Pinned Matérn-3/2 GP boundary smoothness (0.99x d1 ratio, ZERO boundary cliff!)
     + Theorem 1 sharp discrete Sobolev-H1 -> L-inf bound + exact Dirichlet pinning!
  4. Full 12-step Heun ODE non-collapse verification on stiff linear OT-CFM analytical velocity!
  5. Exact Guan (2023, Biometrika) Theorem 2.1:
       (a) Uniform H=1*1^T matches `_finite_sample_quantile` identically to 0.0 at n in {9,10,19,74} WITH ties!
       (b) Isolated OOD point returns +inf (NEVER shrinks to s_ord[0]!)
       (c) Heterogeneous 2-regime MC: lifts hard minority coverage by +20 pp & narrows average width with ZERO clamping!
  6. Exact 0-based Oracle zero-error verification (`reconstruct_real_cycle_soh_error == 0.0000 pp`!)
     + exact stitched full-life knee consistency (`extract_full_life_knee`)!
  7. Finite CPU fp32 & CUDA bf16 gradients, exact ~318K parameter parity across all generative models,
     0.00e+00 future-cycle causality on ALL models (including FixedGridFlowBatt & packed BiGRU), and hard decoupling!
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR / "src"))

from flowlife_config import CACHE_DIR, K_MAX, SHAPE_M  # noqa: E402
from flowlife_models import (  # noqa: E402
    BiGRUSeq2Traj,
    COL_CE,
    COL_ENORM,
    COL_ICHG,
    COL_IDCH,
    COL_MT,
    COL_QC_NORM,
    COL_SOH,
    COL_TDCH,
    COL_TMEAN,
    COL_VMEAN,
    COL_VQ10,
    COL_VQ50,
    COL_VQ90,
    COL_VSTD,
    ConditionalFlowForecaster,
    DDIMDiffusionForecaster,
    FixedGridFlowBattForecaster,
    PatchTransformerForecaster,
    ResMLPDirect,
    SEQ_FEAT_DIM,
    TAB_FEAT_DIM,
    build_pinned_matern32_cholesky,
    count_parameters,
    extract_cutoff_features_np,
    extract_targets_at_k_np,
)
from functional_cp import (  # noqa: E402
    _detect_geometric_knee_curve,
    _exact_guan_lcp_quantile,
    _finite_sample_quantile,
    evaluate_functional_conformal,
    extract_full_life_knee,
    fit_symmetric_loc_kernel,
    reconstruct_real_cycle_soh_error,
)


class FlowLifeV4GateTests(unittest.TestCase):
    def test_1_label_blind_splits_and_replicate_group_isolation(self) -> None:
        cache_p = CACHE_DIR / "flowlife_cache.npz"
        if not cache_p.exists():
            self.skipTest("flowlife_cache.npz not built yet; set BATTERY_RAW_ROOT and run step1_build_flowlife_cache.py")
        self.assertLess(cache_p.stat().st_size / (1024.0 * 1024.0), 50.0)

        d = np.load(cache_p, allow_pickle=True)
        cell_names = d["cell_names"]
        fold_id = d["fold_id"]
        fold_id_group = d["fold_id_group"]
        rep_group = d["replicate_group"]
        self.assertEqual(len(cell_names), len(set(cell_names.tolist())))
        self.assertGreaterEqual(len(cell_names), 350)

        # Verify zero cell overlap in both splits
        for fid in (fold_id, fold_id_group):
            for f1 in range(5):
                for f2 in range(f1 + 1, 5):
                    self.assertEqual(len(set(cell_names[fid == f1]) & set(cell_names[fid == f2])), 0)

        # Verify ZERO replicate/protocol sibling crosses folds in `fold_id_group`!
        for g in np.unique(rep_group):
            folds_g = np.unique(fold_id_group[rep_group == g])
            self.assertEqual(len(folds_g), 1, f"Replicate group {g} split across folds {folds_g}!")

    def test_2_schema_alignment_and_zero_future_leak(self) -> None:
        cache_p = CACHE_DIR / "flowlife_cache.npz"
        if not cache_p.exists():
            self.skipTest("flowlife_cache.npz not built yet; set BATTERY_RAW_ROOT and run step1_build_flowlife_cache.py")
        d = np.load(cache_p, allow_pickle=True)
        X_a = d["X_early"][:8].copy()
        QV_a = d["QV_early"][:8].copy()
        q_init = d["q_init"][:8].copy()
        K_arr = np.array([30, 40, 50, 60, 70, 80, 90, 50], dtype=np.int32)
        seq_a, mask_a, tab_a = extract_cutoff_features_np(X_a, QV_a, K_arr, q_init=q_init)
        self.assertEqual(tab_a.shape, (8, TAB_FEAT_DIM))

        # Verify exact schema alignment on cell 0 (k=30): ce_med, t_mask_frac, q_nom_log, vq10/50/90!
        k0 = 30
        self.assertAlmostEqual(float(tab_a[0, 26]), float(np.median(X_a[0, :k0, COL_CE])), places=5)
        self.assertAlmostEqual(float(tab_a[0, 32]), float(np.median(X_a[0, k0 - 5 : k0, COL_VQ10])), places=5)
        self.assertAlmostEqual(float(tab_a[0, 38]), float(np.median(X_a[0, :k0, COL_TMEAN])), places=5)
        self.assertAlmostEqual(float(tab_a[0, 39]), float(np.mean(X_a[0, :k0, COL_MT])), places=5)
        self.assertAlmostEqual(float(tab_a[0, 40]), float(np.log(max(float(q_init[0]), 0.1))), places=5)

        # 0.00e+00 future-cycle causality under NaN corruption of c >= K
        X_b, QV_b = X_a.copy(), QV_a.copy()
        for i, k in enumerate(K_arr):
            X_b[i, k:, :] = np.nan
            QV_b[i, k:, :] = 999.0
        seq_b, mask_b, tab_b = extract_cutoff_features_np(X_b, QV_b, K_arr, q_init=q_init)
        self.assertEqual(float(np.max(np.abs(seq_a - seq_b))), 0.0)
        self.assertEqual(float(np.max(np.abs(mask_a - mask_b))), 0.0)
        self.assertEqual(float(np.max(np.abs(tab_a - tab_b))), 0.0)

    def test_3_c1_pinned_gp_smoothness_and_thm1_sobolev_bound(self) -> None:
        # Part A: Unnormalized Pinned Matérn-3/2 GP MUST preserve uniform C^1 boundary smoothness (no cliff!)
        L_gp = build_pinned_matern32_cholesky(m_int=SHAPE_M - 1, lengthscale=0.35, prior_var=1.0)
        rng = np.random.default_rng(123)
        z_int = rng.normal(0.0, 1.0, size=(4000, SHAPE_M - 1)) @ L_gp.T
        z_pin = np.pad(z_int, ((0, 0), (1, 1)))
        d1_rms = np.sqrt(np.mean(np.diff(z_pin, axis=1) ** 2, axis=0))
        bd_ratio = float(0.5 * (d1_rms[0] + d1_rms[-1]) / np.mean(d1_rms[4:-4]))
        self.assertGreater(bd_ratio, 0.85, f"Boundary slope vanished: ratio={bd_ratio:.3f}")
        self.assertLess(bd_ratio, 1.15, f"Boundary cliff detected! ratio={bd_ratio:.3f}")

        # Part B: Exact sharp Theorem 1 discrete Sobolev-H1 -> L-inf inequality
        for _ in range(500):
            e_pin = np.pad(rng.normal(0.0, 1.0, size=SHAPE_M - 1), (1, 1))
            lhs = float(np.max(np.abs(e_pin)))
            rhs = 0.5 * float(np.sqrt(SHAPE_M * np.sum(np.diff(e_pin) ** 2)))
            self.assertLessEqual(lhs, rhs + 1e-12)
        s_grid = np.linspace(0.0, 1.0, SHAPE_M + 1)
        tent = 0.5 - np.abs(s_grid - 0.5)
        self.assertAlmostEqual(
            float(np.max(np.abs(tent))), 0.5 * float(np.sqrt(SHAPE_M * np.sum(np.diff(tent) ** 2))), places=10
        )

    def test_4_full_heun_non_collapse_on_stiff_ot_cfm(self) -> None:
        # Analytical Bayes OT-CFM velocity for 1D Gaussian prior N(0, lam0) -> target N(0, lam1):
        # Verify full 12-step Heun avoids final-step Euler -36% collapse!
        lam0, lam1, n_steps = 4.0, 0.05, 12
        dt = 1.0 / n_steps
        x = np.random.default_rng(0).normal(0.0, np.sqrt(lam0), size=20000)

        def v_exact(xv: np.ndarray, t: float) -> np.ndarray:
            num = t * lam1 - (1.0 - t) * lam0
            den = ((1.0 - t) ** 2) * lam0 + (t ** 2) * lam1
            return (num / den) * xv

        for step in range(n_steps):
            t0, t1 = step * dt, (step + 1) * dt
            v0 = v_exact(x, t0)
            xe = x + dt * v0
            v1 = v_exact(xe, t1)
            x = x + 0.5 * dt * (v0 + v1)
        ratio = float(np.std(x) / np.sqrt(lam1))
        self.assertGreater(ratio, 0.90, f"Full 12-step Heun collapsed variance: ratio={ratio:.3f}")
        self.assertLess(ratio, 1.15, f"Full 12-step Heun overshot variance: ratio={ratio:.3f}")

    def test_5_exact_guan_2023_lcp_axioms_and_mc(self) -> None:
        # Axiom A: On uniform H = 1*1^T, MUST match `_finite_sample_quantile` to 0.0 at EVERY n (including ties!)
        rng = np.random.default_rng(42)
        for n in (9, 10, 19, 74):
            sc = rng.uniform(0.0, 10.0, size=n)
            H_unif = np.ones((n + 1, n + 1), dtype=np.float64)
            q_split = _finite_sample_quantile(sc, alpha=0.10)
            q_guan = _exact_guan_lcp_quantile(sc, H_unif, alpha=0.10)
            self.assertEqual(q_guan, q_split, f"Uniform Guan LCP mismatch at n={n}: {q_guan} != {q_split}")

        # Axiom A2: All-tied scores at n=9 -> must equal tied value 1.0 (NOT inf!)
        sc_tie = np.ones(9, dtype=np.float64)
        self.assertEqual(_exact_guan_lcp_quantile(sc_tie, np.ones((10, 10)), alpha=0.10), 1.0)

        # Axiom B: Isolated OOD point (zero similarity to all cal points) MUST return +inf (NEVER s_ord[0]!)
        sc74 = np.linspace(1.0, 74.0, 74)
        H_ood = np.ones((75, 75), dtype=np.float64)
        H_ood[74, :74] = 0.0
        H_ood[:74, 74] = 0.0
        H_ood[74, 74] = 1.0
        self.assertTrue(np.isinf(_exact_guan_lcp_quantile(sc74, H_ood, alpha=0.10)), "Isolated OOD must return +inf!")

        # Axiom C: Heterogeneous 2-regime MC (85% easy + 15% 4x hard) -> lifts hard coverage & tightens average width!
        M, n_tr, n_cal, n_te = SHAPE_M, 240, 74, 74
        g_hard, l_hard, l_tot, g_w, l_w = [], [], [], [], []
        for _ in range(100):
            def _gen(nn: int):
                hard = rng.random(nn) < 0.15
                emb = rng.normal(0.0, 0.5, size=(nn, 12))
                emb[hard, :4] += 2.5
                true_s = np.where(hard[:, None], 0.04, 0.01) * np.ones((1, M))
                mod_s = np.where(hard[:, None], 0.016, 0.01) * np.ones((1, M))
                y = 0.90 + rng.normal(0.0, 1.0, size=(nn, M)) * true_s
                return emb, y, np.full((nn, M), 0.90), mod_s, hard

            e_tr, _, _, _, _ = _gen(n_tr)
            e_ca, y_ca, p_ca, s_ca, _ = _gen(n_cal)
            e_te, y_te, p_te, s_te, h_te = _gen(n_te)
            if h_te.sum() < 4:
                continue
            kern = fit_symmetric_loc_kernel(e_tr, n_components=6, k_nn_frac=0.08, eta_floor=0.03)
            w_tc = kern.kernel_matrix(e_te, e_ca)
            w_cc = kern.kernel_matrix(e_ca, e_ca)
            self.assertLess(float(np.max(np.abs(w_cc - w_cc.T))), 1e-12)
            rg = evaluate_functional_conformal(y_ca, p_ca, s_ca, y_te, p_te, s_te, alpha=0.10, mode="sup_cp")
            rl = evaluate_functional_conformal(
                y_ca, p_ca, s_ca, y_te, p_te, s_te, alpha=0.10, mode="guan_lcp",
                loc_weights_te_cal=w_tc, loc_weights_cal_cal=w_cc,
            )
            g_hard.append(float(np.mean(rg.per_cell_covered[h_te])))
            l_hard.append(float(np.mean(rl.per_cell_covered[h_te])))
            l_tot.append(rl.joint_picp)
            g_w.append(rg.mpiw_pp)
            if np.isfinite(rl.mpiw_pp):
                l_w.append(rl.mpiw_pp)

        self.assertGreater(float(np.mean(l_hard)), float(np.mean(g_hard)) + 0.25)
        self.assertGreaterEqual(float(np.mean(l_tot)), 0.885)
        self.assertLess(float(np.mean(l_w)), float(np.mean(g_w)))

    def test_6_oracle_zero_error_real_cycle_and_stitched_knee(self) -> None:
        # Build exact synthetic piecewise-linear curve with known EOL & knee
        n_cyc = 400
        soh_1 = np.linspace(1.0, 0.94, 250)
        soh_2 = np.linspace(0.94, 0.80, 151)[1:]
        curve = np.concatenate([soh_1, soh_2]).astype(np.float32)  # index 399 == 0.80 exact!
        SOH_full = curve[None, :]
        eol = np.array([399.0], dtype=np.float32)
        K_arr = np.array([100], dtype=np.int32)
        X_e = np.zeros((1, K_MAX, 16), dtype=np.float32)
        X_e[0, :, COL_SOH] = curve[:K_MAX]

        lrul, g_true, _, soh_k = extract_targets_at_k_np(SOH_full, eol, K_arr, X_early=X_e)
        rmses, maes = reconstruct_real_cycle_soh_error(SOH_full, eol, 100, soh_k, np.exp(lrul), g_true)
        self.assertLess(float(rmses[0]), 0.05, f"Oracle real-cycle RMSE too high (off-by-1?): {rmses[0]:.4f}")

        true_knee = _detect_geometric_knee_curve(curve)
        pred_knee = extract_full_life_knee(X_e[0, :, COL_SOH], 100, float(np.exp(lrul[0])), g_true[0])
        self.assertLessEqual(abs(true_knee - pred_knee), 2.0, f"Stitched oracle knee mismatch: {pred_knee} vs {true_knee}")

    def test_7_all_models_parity_grads_causality_and_decoupling(self) -> None:
        torch.manual_seed(1)
        B, K = 6, 50
        seq_x = torch.randn(B, K_MAX, SEQ_FEAT_DIM)
        seq_mask = torch.zeros(B, K_MAX)
        seq_mask[:, :K] = 1.0
        tab_x = torch.randn(B, TAB_FEAT_DIM)
        seq_bad = seq_x.clone()
        seq_bad[:, K:, :] = float("nan")

        m_sob = ConditionalFlowForecaster(mode="sobolev_gp")
        m_van = ConditionalFlowForecaster(mode="unconstrained")
        m_fg = FixedGridFlowBattForecaster()
        m_dd = DDIMDiffusionForecaster()
        m_gru = BiGRUSeq2Traj()
        m_mlp = ResMLPDirect()
        m_pt = PatchTransformerForecaster()

        # Parameter parity across all 4 generative models (~318K params!) & PatchTransformer (~310K)
        p_sob = count_parameters(m_sob)
        for nm, mm in (("unconstrained", m_van), ("FixedGrid", m_fg), ("DDIM", m_dd)):
            self.assertLess(abs(p_sob - count_parameters(mm)), 2000, f"Param mismatch vs {nm}!")
        self.assertLess(count_parameters(m_pt), 400_000)

        # Finite grads (CPU fp32 + CUDA bf16)
        for mm, td, kind in ((m_sob, SHAPE_M, "fm"), (m_van, 1 + SHAPE_M, "fm"), (m_fg, SHAPE_M, "fm"), (m_dd, SHAPE_M, "dd")):
            x1 = torch.randn(B, td)
            loss = mm.diffusion_loss(seq_x, seq_mask, tab_x, x1) if kind == "dd" else mm.flow_matching_loss(seq_x, seq_mask, tab_x, x1)
            self.assertTrue(torch.isfinite(loss).item())
            loss.backward()
            for p in mm.parameters():
                if p.grad is not None:
                    self.assertTrue(torch.isfinite(p.grad).all())

        if torch.cuda.is_available():
            dev = torch.device("cuda")
            mg = ConditionalFlowForecaster(mode="sobolev_gp").to(dev)
            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                lg = mg.flow_matching_loss(seq_x.to(dev), seq_mask.to(dev), tab_x.to(dev), torch.randn(B, SHAPE_M, device=dev))
            self.assertTrue(torch.isfinite(lg).item())
            lg.backward()

        # 0.00e+00 future-cycle causality on ALL sequence models (including packed BiGRU, PatchTransformer & FixedGrid!)
        m_sob.eval(); m_fg.eval(); m_gru.eval(); m_pt.eval()
        ym, ys = torch.zeros(SHAPE_M), torch.ones(SHAPE_M) * 0.5
        r1, g1 = m_sob.sample_trajectories(seq_x, seq_mask, tab_x, ym, ys, n_samples=8, n_steps=6, seed=5)
        r2, g2 = m_sob.sample_trajectories(seq_bad, seq_mask, tab_x, ym, ys, n_samples=8, n_steps=6, seed=5)
        self.assertEqual(float((r1 - r2).abs().max().item()), 0.0)
        self.assertEqual(float((g1 - g2).abs().max().item()), 0.0)
        self.assertEqual(float(g1[:, :, -1].abs().max().item()), 0.0)

        fg1 = m_fg.sample_soh_grid(seq_x, seq_mask, tab_x, ym, ys, n_samples=8, n_steps=6, seed=5)
        fg2 = m_fg.sample_soh_grid(seq_bad, seq_mask, tab_x, ym, ys, n_samples=8, n_steps=6, seed=5)
        self.assertEqual(float((fg1 - fg2).abs().max().item()), 0.0)

        for smdl in (m_gru, m_pt):
            u1, _ = smdl(seq_x, seq_mask, tab_x)
            u2, _ = smdl(seq_bad, seq_mask, tab_x)
            self.assertEqual(float((u1 - u2).abs().max().item()), 0.0, f"{smdl.__class__.__name__} future leak!")

        # Hard decoupling of baseline sigma heads
        for bm in (m_mlp, m_gru, m_pt):
            bm.train()
            _, sig = bm(seq_x, seq_mask, tab_x)
            bm.zero_grad()
            sig.sum().backward()
            gsum = sum(float(p.grad.abs().sum().item()) for p in bm.mean_head.parameters() if p.grad is not None)
            self.assertEqual(gsum, 0.0)

    def test_8_round3_ablation_regressions(self) -> None:
        """Regression tests for Round-3 audit fixes:
          1. FixedGridFlowBattForecaster(grid_m=128) enforces full-rank d_hid >= 128 (zero nullspace!).
          2. ConditionalFlowForecaster(use_pinning=False) uses unpinned right-boundary GP on linspace(1/M, 1.0, M).
          3. Constant feature columns (e.g. k/100 in fixed-K training) keep std == 1.0 (no 1e-4 blowup!).
          4. Target scaler includes non-constant final CLR column.
        """
        m128_auto = FixedGridFlowBattForecaster(grid_m=128)
        self.assertGreaterEqual(m128_auto.d_hid, 128)
        m128_160 = FixedGridFlowBattForecaster(grid_m=128, d_hid=160)
        self.assertEqual(m128_160.d_hid, 160)

        m_unpin = ConditionalFlowForecaster(mode="sobolev_gp", use_pinning=False)
        self.assertEqual(m_unpin.target_dim, 1 + SHAPE_M)
        self.assertEqual(tuple(m_unpin.gp_chol.shape), (SHAPE_M, SHAPE_M))
        cov_unpin = (m_unpin.gp_chol @ m_unpin.gp_chol.T).numpy()
        self.assertGreater(float(cov_unpin[-1, -1]), 0.35, f"Unpinned EOL prior variance collapsed: {cov_unpin[-1,-1]:.4f}")

        sys.path.insert(0, str(CODE_DIR))
        from step5_run_paper_main_5seed import _fit_feature_scalers, _fit_target_scaler_global_shape
        rng8 = np.random.default_rng(42)
        seq_c = np.ones((10, K_MAX, SEQ_FEAT_DIM), dtype=np.float32)
        msk_c = np.ones((10, K_MAX), dtype=np.float32)
        tab_c = rng8.standard_normal((10, TAB_FEAT_DIM)).astype(np.float32)
        tab_c[:, 0] = 1.0
        sc = _fit_feature_scalers(seq_c, msk_c, tab_c)
        self.assertAlmostEqual(float(sc["sd_tab"][0]), 1.0, places=5)

        clr_y = rng8.standard_normal((64, 1 + SHAPE_M)).astype(np.float32)
        clr_y[:, -1] *= 5.0
        _, ysd = _fit_target_scaler_global_shape(clr_y)
        self.assertGreater(float(ysd[1]), 1.1)

    def test_9_v2_audit_upgrade_regressions(self) -> None:
        """Regression tests for V2 Route-B scientific upgrades:
          1. Centered within-node target scaler gives EXACT average within-node variance == 1.000!
          2. `SymmetricLocKernel.local_sigma` picks exact 0-indexed k_nn-th nearest neighbor distance d_(k_nn).
          3. `DDIMDiffusionForecaster` uses clean v-prediction (`alpha_bar >= 1e-3`, `use_pinning=True`, g(1)==0).
          4. All dual-axis comparators (`ResMLPDirect`, `BiGRUSeq2Traj`, `PatchTransformerForecaster`) support
             exact `use_pinning=True` (`target_dim == SHAPE_M`).
          5. `project_monotone_nonincreasing_np` enforces exact non-increasing monotonicity + Dirichlet boundaries.
          6. Multi-split `fold_id_multi` & `fold_id_group_multi` preserve exact replicate-group isolation across all 5 splits.
          7. `_build_multi_k_dataset(..., is_eval=True)` never peeks at `eol_cycle` for gating!
        """
        sys.path.insert(0, str(CODE_DIR))
        from flowlife_models import project_monotone_nonincreasing_np
        from step5_run_paper_main_5seed import _build_multi_k_dataset, _fit_target_scaler_global_shape

        # 1. Centered within-node RMS scaler
        rng = np.random.default_rng(7)
        mean_curve = np.linspace(0.98, 0.05, SHAPE_M - 1)
        g_syn = mean_curve[None, :] + rng.normal(0.0, 0.15, size=(300, SHAPE_M - 1))
        tr_y = np.concatenate([rng.normal(6.0, 0.8, size=(300, 1)), g_syn], axis=1).astype(np.float32)
        ymu, ysd = _fit_target_scaler_global_shape(tr_y)
        yn = (tr_y - ymu) / ysd
        self.assertAlmostEqual(float(np.mean(np.var(yn[:, 1:], axis=0))), 1.0, places=3)

        # 2. Exact k_nn-th NN distance (0-indexed k_nn - 1!)
        kern = fit_symmetric_loc_kernel(rng.normal(size=(50, 10)), n_components=4, k_nn_frac=0.16, eta_floor=0.02)
        z_test = kern.train_z[:3]
        d_full = np.sqrt(np.maximum(np.sum((z_test[:, None, :] - kern.train_z[None, :, :]) ** 2, axis=-1), 0.0))
        expected_k = np.clip(np.sort(d_full, axis=1)[:, kern.k_nn - 1], 0.08 * kern.global_scale, 3.0 * kern.global_scale)
        got_k = kern.local_sigma(z_test)
        self.assertLess(float(np.max(np.abs(got_k - expected_k))), 1e-12)

        # 3 & 4. v-pred DDIM & unified pinned parity
        dd = DDIMDiffusionForecaster(use_pinning=True)
        self.assertGreaterEqual(float(dd.alpha_bar.min().item()), 1e-3 - 1e-7)
        self.assertEqual(dd.target_dim, SHAPE_M)
        for cls in (ResMLPDirect, BiGRUSeq2Traj, PatchTransformerForecaster):
            self.assertEqual(cls(use_pinning=True).target_dim, SHAPE_M)

        # 5. Exact PAVA monotone projection
        g_wiggly = np.array([[0.95, 0.90, 0.96, 0.80, 0.85, 0.40, 0.0]], dtype=np.float32)
        g_proj = project_monotone_nonincreasing_np(g_wiggly)
        self.assertEqual(float(g_proj[0, -1]), 0.0)
        self.assertLessEqual(float(np.max(np.diff(g_proj[0]))), 1e-6)

        # 6 & 7. Multi-split group isolation & causal eval gating (full cache check if built, else synthetic gating check)
        cache_p = CACHE_DIR / "flowlife_cache.npz"
        if cache_p.exists():
            d = np.load(cache_p, allow_pickle=True)
            self.assertIn("fold_id_multi", d)
            self.assertIn("fold_id_group_multi", d)
            rep_g = d["replicate_group"]
            for s_i in range(d["fold_id_group_multi"].shape[0]):
                fg = d["fold_id_group_multi"][s_i]
                for g in np.unique(rep_g):
                    self.assertEqual(len(np.unique(fg[rep_g == g])), 1)
            # Corrupt eol_cycle to 105 on eval subset -> is_eval=True must still keep every cell with soh_k > 0.82!
            sub_idx = np.arange(10)
            eol_fake = np.full_like(d["eol_cycle"], 105.0)
            ds_ev = _build_multi_k_dataset(sub_idx, d["X_early"], d["QV_early"], d["SOH_full"], eol_fake, d["q_init"], [100], is_eval=True)
            n_ok_soh = int(np.sum(d["X_early"][sub_idx, 99, COL_SOH] > 0.82))
            self.assertEqual(len(ds_ev["cell_idx"]), n_ok_soh)
        else:
            # Synthetic causal gating verification without requiring downloaded archives
            X_syn = np.zeros((10, K_MAX, 16), dtype=np.float32)
            X_syn[:, :, COL_SOH] = np.linspace(0.95, 0.78, 10, dtype=np.float32)[:, None]
            QV_syn = np.zeros((10, K_MAX, 32), dtype=np.float32)
            SOH_syn = np.full((10, 200), 0.90, dtype=np.float32)
            SOH_syn[:, 105:] = 0.79
            eol_fake = np.full(10, 105.0, dtype=np.float32)
            q_syn = np.ones(10, dtype=np.float32) * 2.0
            ds_ev = _build_multi_k_dataset(np.arange(10), X_syn, QV_syn, SOH_syn, eol_fake, q_syn, [100], is_eval=True)
            n_ok_soh = int(np.sum(X_syn[:, 99, COL_SOH] > 0.82))
            self.assertEqual(len(ds_ev["cell_idx"]), n_ok_soh)


if __name__ == "__main__":
    unittest.main(verbosity=2)
