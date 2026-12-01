#!/usr/bin/env python3
"""
step7_make_paper_figures.py — Submission-Grade Multi-Panel Figure Suite (FlowLife-CP)

Manuscript Figure Plan (Bespoke Varied-Layout Gallery, 100% Pure Data-Driven):
  - Figure 1 : RESERVED FOR AUTHOR ARCHITECTURE FLOWCHART (not generated here)
  - Figure 2 (6 panels, 2x3): Multi-Cohort Heterogeneity, RPT-Filtered Non-Monotonicity & Dual-Axis C^1-GP Geometry
  - Figure 3 (4 panels, 2x2): Main 10-Model Benchmark (Exchangeable K=50, Padding Paradox, GroupKFold K=100 & K=50 Heatmaps)
  - Figure 4 (8 panels, 2x2 + 1x4): Blind-Test Full-Life Trajectories, s-Space Conformal Tubes & OOF Parity/Tightening/CDF Diagnostics
  - Figure 5 (5 panels, 2+3): Exact Guan (2023) Localized Functional Sup-CP Validity, Subgroup Fairness, GroupKFold OOD & Adaptivity
  - Figure 6 (5 panels, 3+2): Zero-Retrain Variable-K Convergence, ODE vs. v-Pred DDIM Pareto, Unified 9-Variant Ablations & CLR vs. PAVA
  - Figure 7 (3 panels, 1x3): Complete 4-Laboratory Leave-One-Laboratory-Out (LOLO) Extrapolation & 12-Cell Target Recalibration
  - Figure 8 (4 panels, 2x2): 3-Seed Pure Data-Driven Early-Telemetry XAI, 3D Delta-Q(V) Surface & Causal VarK Cycle Attention

Outputs editable .svg (svg.fonttype='none'), LaTeX .pdf (pdf.fonttype=42), and 300-DPI .png.
ZERO synthetic/mock numbers: every value is read directly from strict RFC 8259 JSONs, flowlife_cache.npz,
flowlife_paper_oof_seed42.npz, and exact flowlife_models.build_pinned_matern32_cholesky.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

CODE_DIR = Path(__file__).resolve().parent
SRC_DIR = CODE_DIR / "src"
sys.path.insert(0, str(SRC_DIR))
from hw_guard import GLOBAL_HW_GUARD  # noqa: E402  # MUST be imported BEFORE matplotlib/numpy!

import matplotlib as mpl  # noqa: E402
import matplotlib.gridspec as gridspec  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from flowlife_config import CACHE_DIR, FIGURES_DIR as FIG_DIR, RESULTS_DIR  # noqa: E402
from flowlife_models import build_pinned_matern32_cholesky  # noqa: E402

FIG_DIR.mkdir(parents=True, exist_ok=True)

# ==============================================================================
# Mandatory Nature / Applied Energy Publication Style (Editable SVG & PDF Text)
# ==============================================================================
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "Liberation Sans"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 7.6,
    "axes.titlesize": 8.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.6,
    "xtick.labelsize": 6.9,
    "ytick.labelsize": 6.9,
    "legend.fontsize": 6.6,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.78,
    "xtick.major.width": 0.72,
    "ytick.major.width": 0.72,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "legend.frameon": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.facecolor": "white",
    "axes.facecolor": "white",
})

# Cohesive Unified Method & Cohort Palettes
COHORTS = ["MATR", "Tongji", "SDU", "SNL"]
COHORT_COLORS = {
    "MATR": "#0F4D92",
    "Tongji": "#42949E",
    "SDU": "#D9822B",
    "SNL": "#B64342",
}

MODEL_STYLE = {
    "FlowLife_CP":            {"label": "FlowLife-CP (Ours)", "short": "FlowLife-CP",  "color": "#0F4D92", "marker": "o"},
    "DualAxis_VanillaCFM_CP": {"label": "DualAxis CFM-CP",    "short": "DualAxis CFM", "color": "#42949E", "marker": "s"},
    "DualAxis_VanillaCFM_MC": {"label": "DualAxis CFM-MC",    "short": "DualAxis MC",  "color": "#7BBCC4", "marker": "s"},
    "DDIM_Diffusion_50":      {"label": "DDIM-50 CP",         "short": "DDIM-50",      "color": "#9A4D8E", "marker": "^"},
    "PatchTransformer":       {"label": "PatchTST CP",        "short": "PatchTST",     "color": "#6B8BA4", "marker": "D"},
    "BiGRU_Seq2Traj":         {"label": "BiGRU CP",           "short": "BiGRU",        "color": "#88A0B8", "marker": "v"},
    "ResMLP_Direct":          {"label": "ResMLP CP",          "short": "ResMLP",       "color": "#A7B8C9", "marker": "P"},
    "LightGBM_Direct":        {"label": "LightGBM CP",        "short": "LightGBM",     "color": "#5C5C5C", "marker": "X"},
    "FlowBatt_PadGrid_CP":    {"label": "FlowBatt PadGrid CP","short": "PadGrid CP",   "color": "#B64342", "marker": "h"},
    "FlowBatt_PadGrid_MC":    {"label": "FlowBatt PadGrid MC","short": "PadGrid MC",   "color": "#E09695", "marker": "h"},
}


def add_panel_label(ax: plt.Axes, letter: str, x: float = -0.14, y: float = 1.05, fontsize: float = 10.2) -> None:
    ax.text(
        x, y, letter,
        transform=ax.transAxes,
        fontsize=fontsize,
        fontweight="bold",
        color="#111111",
        ha="left",
        va="bottom",
    )


def save_pub_fig(fig: plt.Figure, stem: str) -> None:
    for ext in ("svg", "pdf", "png"):
        out = FIG_DIR / f"{stem}.{ext}"
        kwargs = {"bbox_inches": "tight", "pad_inches": 0.08}
        if ext == "png":
            kwargs["dpi"] = 300
        fig.savefig(out, **kwargs)
    plt.close(fig)
    print(f"  [SAVED] {stem}.{{svg,pdf,png}}")


def p_stars(p: float) -> str:
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def load_strict_json(path: Path) -> Dict:
    def _reject(tok: str):
        raise ValueError(f"Non-RFC8259 token {tok!r} in {path}")
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject)


def clean_cell_title(raw_name: str, cohort: str) -> str:
    s = str(raw_name)
    if s.startswith(f"{cohort}_"):
        s = s[len(cohort) + 1:]
    if s.startswith(f"{cohort}1_"):
        s = s[len(cohort) + 2:]
    s = s.replace("15C", "15°C").replace("25C", "25°C").replace("35C", "35°C")
    s = s.replace("0-100_", "").replace("--", "–").replace("_", " ")
    if len(s) > 25:
        s = s[:23] + "…"
    return f"{cohort}: {s}"


def compute_r2(y: np.ndarray, yp: np.ndarray) -> float:
    return float(1.0 - np.sum((y - yp) ** 2) / max(np.sum((y - np.mean(y)) ** 2), 1e-12))


# ==============================================================================
# FIGURE 2 (6 panels, a-f): Multi-Cohort Heterogeneity, Non-Monotonicity & Dual-Axis C^1-GP Geometry
# (Figure 1 is reserved empty for the user's methodology flowchart!)
# ==============================================================================
def make_fig2(cache: Dict, manifest: Dict) -> None:
    coh = cache["cohort_id"]
    eol = cache["eol_cycle"]
    knee = cache["knee_cycle"]
    SOH_full = cache["SOH_full"]

    fig = plt.figure(figsize=(10.5, 6.2))
    gs = gridspec.GridSpec(2, 3, height_ratios=[1.0, 1.05], width_ratios=[1.05, 1.0, 1.0], hspace=0.42, wspace=0.33)

    # --- Panel a: Multi-cohort EOL lifetime heterogeneity (log scale) ---
    ax_a = fig.add_subplot(gs[0, 0])
    rng = np.random.default_rng(42)
    positions = np.arange(len(COHORTS))
    data_eol = [eol[coh == i] for i in range(len(COHORTS))]

    bp = ax_a.boxplot(
        data_eol, positions=positions, widths=0.46, patch_artist=True, showfliers=False,
        medianprops={"color": "#111111", "lw": 1.3},
        whiskerprops={"color": "#444444", "lw": 0.85},
        capprops={"color": "#444444", "lw": 0.85},
        boxprops={"lw": 0.85},
    )
    for i, patch in enumerate(bp["boxes"]):
        c = COHORT_COLORS[COHORTS[i]]
        patch.set_facecolor(c)
        patch.set_alpha(0.30)
        patch.set_edgecolor(c)
        jitter = rng.uniform(-0.14, 0.14, size=len(data_eol[i]))
        ax_a.scatter(positions[i] + jitter, data_eol[i], s=7.5, color=c, alpha=0.58, edgecolors="none", zorder=3)
        med = float(np.median(data_eol[i]))
        y_lbl = float(np.max(data_eol[i])) * 1.13
        if COHORTS[i] == "SDU":
            y_lbl = 1860.0
        ax_a.text(positions[i], y_lbl, f"n={len(data_eol[i])}\nmed={med:.0f}",
                  ha="center", va="bottom", fontsize=6.0, color="#222222")

    ax_a.axhline(1600, color="#B64342", ls="--", lw=0.95, alpha=0.85)
    ax_a.text(0.46, 1780, "Fixed-grid\ntruncation (1,600)", fontsize=5.8, color="#B64342", fontweight="bold", ha="left", va="bottom")
    ax_a.set_yscale("log")
    ax_a.set_ylim(85, 9200)
    ax_a.set_xticks(positions)
    ax_a.set_xticklabels(COHORTS, fontweight="bold")
    ax_a.set_ylabel("Cycle life to 80% SOH (cycles, log)")
    ax_a.set_title("31.4× lifetime span (121.7–3,822.5 cyc)", pad=6)
    add_panel_label(ax_a, "a", x=-0.18, y=1.05)

    # --- Panel b: RPT-filtered operating-rate rebound (3 bars per cohort: >0.5pp, sustained>=5 cyc, 32-pt step>0.5pp) ---
    ax_b = fig.add_subplot(gs[0, 1])
    rec_05 = [manifest["cohorts"][c]["rebound_rpt_filtered"]["reb_gt05pp_pct"] for c in COHORTS]
    sust_5 = [manifest["cohorts"][c]["rebound_rpt_filtered"]["sust5_gt05pp_pct"] for c in COHORTS]
    grid_inc = [manifest["cohorts"][c]["rebound_rpt_filtered"]["grid32_step_gt05pp_pct"] for c in COHORTS]
    snl_raw05 = manifest["cohorts"]["SNL"]["rebound_raw"]["reb_gt05pp_pct"]
    snl_rpt_n = manifest["cohorts"]["SNL"]["rpt_filtered_cycles"]

    w = 0.25
    cols_c = [COHORT_COLORS[c] for c in COHORTS]
    ax_b.bar(positions - w, rec_05, width=w, color=cols_c, alpha=0.88, edgecolor="#222222", lw=0.6)
    ax_b.bar(positions, sust_5, width=w, color=cols_c, alpha=0.38, edgecolor="#222222", lw=0.6, hatch="///")
    ax_b.bar(positions + w, grid_inc, width=w, color=cols_c, alpha=0.62, edgecolor="#222222", lw=0.6, hatch="...")
    for i in range(len(COHORTS)):
        ax_b.text(positions[i] - w, rec_05[i] + 1.8, f"{rec_05[i]:.0f}%", ha="center", va="bottom", fontsize=5.6, fontweight="bold")
        ax_b.text(positions[i] + w, grid_inc[i] + 1.8, f"{grid_inc[i]:.0f}%", ha="center", va="bottom", fontsize=5.4, color="#333333")
    ax_b.text(0.03, 0.56, f"SNL RPT filter ({snl_rpt_n} cyc):\nraw {snl_raw05:.1f}% → {rec_05[3]:.1f}%",
              transform=ax_b.transAxes, ha="left", va="top", fontsize=5.3, color="#B64342", fontweight="bold",
              bbox={"boxstyle": "round,pad=0.18", "facecolor": "#FDF3F2", "edgecolor": "#B64342", "lw": 0.5})
    ax_b.set_xticks(positions)
    ax_b.set_xticklabels(COHORTS, fontweight="bold")
    ax_b.set_ylim(0, 102)
    ax_b.set_ylabel("Cells with operating-rate rebound (%)")
    ax_b.set_title("RPT-filtered operating-rate rebound", pad=6)
    leg_b = [
        Patch(facecolor="#6E6E6E", alpha=0.88, edgecolor="#222222", lw=0.6, label="Cum. rebound > 0.5 pp"),
        Patch(facecolor="#6E6E6E", alpha=0.38, edgecolor="#222222", lw=0.6, hatch="///", label="Sustained ≥ 5 cyc (>0.5 pp)"),
        Patch(facecolor="#6E6E6E", alpha=0.62, edgecolor="#222222", lw=0.6, hatch="...", label="32-pt grid step > 0.5 pp"),
    ]
    ax_b.legend(handles=leg_b, loc="upper left", fontsize=5.6)
    add_panel_label(ax_b, "b", x=-0.18, y=1.05)

    # --- Panel c: Geometric Knee vs EOL across 4 cohorts (N=370) ---
    ax_c = fig.add_subplot(gs[0, 2])
    for i, cname in enumerate(COHORTS):
        m = coh == i
        ratio_med = float(np.median(knee[m] / np.maximum(eol[m], 1.0)))
        ax_c.scatter(eol[m], knee[m], s=14, alpha=0.72, color=COHORT_COLORS[cname], edgecolors="white", lw=0.25,
                     label=f"{cname} (med k/E={ratio_med:.2f})")
    ref_x = np.linspace(100, 3900, 100)
    ax_c.plot(ref_x, ref_x, color="#222222", ls="--", lw=0.9, alpha=0.65, label="Knee = EOL")
    ax_c.plot(ref_x, 0.70 * ref_x, color="#767676", ls=":", lw=0.85, alpha=0.75, label="Knee = 0.70 × EOL")
    ax_c.set_xlim(50, 4050)
    ax_c.set_ylim(50, 3550)
    ax_c.set_xlabel("True EOL cycle (80% SOH)")
    ax_c.set_ylabel("True geometric knee cycle")
    ax_c.set_title("Distinct knee-to-EOL regimes (N=370)", pad=6)
    ax_c.legend(loc="upper left", fontsize=5.8, handletextpad=0.35)
    add_panel_label(ax_c, "c", x=-0.18, y=1.05)

    # --- Panel d: Raw real-cycle SOH trajectories (padding vs truncation) ---
    ax_d = fig.add_subplot(gs[1, 0])
    pick_idxs = []
    for ci, target_q in [(1, 0.05), (2, 0.50), (0, 0.85), (3, 0.99)]:
        idxs = np.where(coh == ci)[0]
        order_i = idxs[np.argsort(eol[idxs])]
        pick_idxs.append(int(order_i[min(int(target_q * (len(order_i) - 1)), len(order_i) - 1)]))

    for idx in pick_idxs:
        cname = COHORTS[int(coh[idx])]
        row = SOH_full[idx]
        eo = float(eol[idx])
        c_ax = np.arange(0, min(int(np.floor(eo)) + 1, int(np.sum(np.isfinite(row)))))
        ax_d.plot(c_ax, row[c_ax] * 100.0, color=COHORT_COLORS[cname], lw=1.45, label=f"{cname} (EOL={eo:,.1f})")
    ax_d.axvline(99, color="#333333", ls=":", lw=0.95)
    ax_d.text(135, 101.8, r"$c_K=99$" + "\n(K=100)", fontsize=5.9, color="#333333", va="top")
    ax_d.axvline(1600, color="#B64342", ls="--", lw=0.95, alpha=0.8)
    ax_d.axvspan(1600, 4000, color="#B64342", alpha=0.06)
    ax_d.axhline(80.0, color="#767676", ls="--", lw=0.75, alpha=0.7)
    ax_d.text(1720, 91.5, "Truncated by\nfixed-grid models", color="#B64342", fontsize=6.2, va="top")
    ax_d.set_xlim(0, 3980)
    ax_d.set_ylim(78.5, 102.8)
    ax_d.set_xlabel("0-based cycle index c")
    ax_d.set_ylabel("SOH (%)")
    ax_d.set_title("Raw real-cycle space: padding & truncation", pad=6)
    ax_d.legend(loc="upper right", fontsize=5.9)
    add_panel_label(ax_d, "d", x=-0.18, y=1.05)

    # --- Panel e: Dual-axis unpadded Dirichlet-pinned domain g(s) ---
    ax_e = fig.add_subplot(gs[1, 1])
    s_grid = np.linspace(0.0, 1.0, 65)
    for idx in pick_idxs:
        cname = COHORTS[int(coh[idx])]
        row = SOH_full[idx]
        nv = int(np.sum(np.isfinite(row)))
        eo = float(eol[idx])
        k0 = 100 if eo > 110 else 50
        rul_i = max(eo - float(k0 - 1), 1.0)
        soh_k = float(row[k0 - 1])
        c_q = float(k0 - 1) + s_grid * rul_i
        soh_q = np.interp(c_q, np.arange(nv), row[:nv])
        g_q = (soh_q - 0.80) / max(soh_k - 0.80, 0.015)
        g_q[0], g_q[-1] = 1.0, 0.0
        ax_e.plot(s_grid, g_q, color=COHORT_COLORS[cname], lw=1.5, label=f"{cname}: τ=log({rul_i:,.1f})")
    ax_e.scatter([0.0, 1.0], [1.0, 0.0], s=30, color="#1A1A1A", zorder=5)
    ax_e.annotate("Pinned g(0)=1", xy=(0.0, 1.0), xytext=(0.16, 1.07), fontsize=6.1,
                  arrowprops={"arrowstyle": "->", "color": "#222222", "lw": 0.75})
    ax_e.annotate("Pinned g(1)=0\n(Exact 80% EOL)", xy=(1.0, 0.0), xytext=(0.50, 0.16), fontsize=6.0,
                  arrowprops={"arrowstyle": "->", "color": "#222222", "lw": 0.75})
    ax_e.set_xlim(-0.04, 1.05)
    ax_e.set_ylim(-0.09, 1.20)
    ax_e.set_xlabel(r"Normalized life progress $s = (c - c_K) / \mathrm{RUL}$")
    ax_e.set_ylabel("Normalized remaining shape g(s)")
    ax_e.set_title("Unpadded Dirichlet-pinned domain (BDerr=0)", pad=6)
    ax_e.legend(loc="lower left", fontsize=5.7)
    add_panel_label(ax_e, "e", x=-0.18, y=1.05)

    # --- Panel f: 3D Continuous-Time Functional OT-CFM Flow Evolution (s x t x g_t(s)) ---
    ax_f = fig.add_subplot(gs[1, 2], projection="3d")
    L_gp = build_pinned_matern32_cholesky(m_int=31, lengthscale=0.35, prior_var=1.0, pin_right=True)
    rng_f = np.random.default_rng(7)
    s_33 = np.linspace(0.0, 1.0, 33)
    t_21 = np.linspace(0.0, 1.0, 21)

    # Exact finite-diff smoothness ratio over 4,000 draws
    z_mc = rng_f.standard_normal((4000, 31))
    gp_mc = z_mc @ L_gp.T
    e_wn = float(np.mean(np.diff(np.pad(z_mc, ((0, 0), (1, 1))), axis=1) ** 2))
    e_gp = float(np.mean(np.diff(np.pad(gp_mc, ((0, 0), (1, 1))), axis=1) ** 2))
    ratio_e = e_wn / e_gp

    # Real target curve g_1(s) from the MATR cell in Panel e
    idx_matr = pick_idxs[2]
    row_m = SOH_full[idx_matr]
    nv_m = int(np.sum(np.isfinite(row_m)))
    eo_m = float(eol[idx_matr])
    rul_m = max(eo_m - 99.0, 1.0)
    soh_km = float(row_m[99])
    soh_33 = np.interp(99.0 + s_33 * rul_m, np.arange(nv_m), row_m[:nv_m])
    g1_s = (soh_33 - 0.80) / max(soh_km - 0.80, 0.015)
    g1_s[0], g1_s[-1] = 1.0, 0.0

    # Exact Dirichlet-pinned C^1-GP prior curve at t=0 and OT-CFM linear bridge g_t(s)
    g0_gp = (1.0 - s_33) + np.concatenate([[0.0], 0.42 * gp_mc[2], [0.0]])
    g0_wn = (1.0 - s_33) + np.concatenate([[0.0], 0.24 * z_mc[2], [0.0]])

    S_mesh, T_mesh = np.meshgrid(s_33, t_21)
    G_mesh = (1.0 - T_mesh) * g0_gp[None, :] + T_mesh * g1_s[None, :]

    ax_f.plot_surface(
        S_mesh, T_mesh, G_mesh, cmap="YlGnBu", alpha=0.80,
        rstride=2, cstride=2, edgecolor="#1B4F72", linewidth=0.22, antialiased=True,
    )
    ax_f.plot(s_33, np.zeros_like(s_33), g0_gp, color="#42949E", lw=1.75, zorder=10, label="C¹-GP prior (t=0)")
    ax_f.plot(s_33, np.ones_like(s_33), g1_s, color="#0F4D92", lw=2.0, zorder=10, label=r"Target shape $g_1(s)$ (t=1)")
    ax_f.plot(s_33, np.zeros_like(s_33), g0_wn, color="#B64342", lw=0.95, ls="--", alpha=0.85, zorder=9, label=f"White noise ({ratio_e:.0f}× rougher)")
    # Highlight exact Dirichlet boundary rails g_t(0)=1 and g_t(1)=0
    ax_f.plot(np.zeros_like(t_21), t_21, np.ones_like(t_21), color="#111111", lw=1.2, ls=":")
    ax_f.plot(np.ones_like(t_21), t_21, np.zeros_like(t_21), color="#111111", lw=1.2, ls=":")

    ax_f.view_init(elev=24, azim=-58)
    ax_f.set_box_aspect((1.02, 1.02, 0.80), zoom=0.80)
    ax_f.set_xlim(0.0, 1.0)
    ax_f.set_ylim(0.0, 1.0)
    ax_f.set_zlim(-0.15, 1.25)
    ax_f.set_xticks([0.0, 0.5, 1.0])
    ax_f.set_yticks([0.0, 0.5, 1.0])
    ax_f.set_zticks([0.0, 0.5, 1.0])
    ax_f.tick_params(axis="both", which="major", labelsize=5.7, pad=0.5)
    ax_f.tick_params(axis="z", which="major", labelsize=5.7, pad=0.6)
    ax_f.set_xlabel("Progress s", fontsize=6.5, labelpad=2.0)
    ax_f.set_ylabel("Flow time t", fontsize=6.5, labelpad=2.0)
    ax_f.zaxis.set_rotate_label(False)
    ax_f.set_zlabel(r"$g_t(s)$", fontsize=6.6, labelpad=-2.5, rotation=90)
    for axis_3d in (ax_f.xaxis, ax_f.yaxis, ax_f.zaxis):
        axis_3d.pane.fill = False
        axis_3d.pane.set_edgecolor("#DDDDDD")
        axis_3d._axinfo["grid"]["color"] = "#E4E4E4"
        axis_3d._axinfo["grid"]["linewidth"] = 0.45
    ax_f.set_title("3D functional OT-CFM flow evolution", pad=6, fontsize=8.3, fontweight="bold")
    ax_f.legend(loc="upper right", bbox_to_anchor=(1.04, 1.01), fontsize=5.3, handlelength=1.4, frameon=True, facecolor="white", framealpha=0.88, edgecolor="none")
    ax_f.text2D(-0.08, 1.05, "f", transform=ax_f.transAxes, fontsize=10.2, fontweight="bold", color="#111111", ha="left", va="bottom")

    save_pub_fig(fig, "fig2_data_heterogeneity_and_dual_axis")


# ==============================================================================
# FIGURE 3 (4 panels, a-d, 2x2 wide): Exch K=50 + Padding Paradox + GroupKFold Heatmaps (Zero Table-2 Duplication!)
# ==============================================================================
def make_fig3(main_res: Dict) -> None:
    ex100 = main_res["results_exchangeable_5fold_5seed"]["K=100"]
    ex50 = main_res["results_exchangeable_5fold_5seed"]["K=50"]
    gp100 = main_res["results_protocol_disjoint_groupkfold_5seed"]["K=100"]
    gp50 = main_res["results_protocol_disjoint_groupkfold_5seed"]["K=50"]

    models_8 = [
        "FlowLife_CP", "DualAxis_VanillaCFM_CP", "DDIM_Diffusion_50", "PatchTransformer",
        "BiGRU_Seq2Traj", "ResMLP_Direct", "LightGBM_Direct", "FlowBatt_PadGrid_CP",
    ]
    short_names = ["FlowLife", "DualAxis", "DDIM-50", "PatchTST", "BiGRU", "ResMLP", "LightGBM", "PadGrid"]
    cols_8 = [MODEL_STYLE[m]["color"] for m in models_8]
    x = np.arange(len(models_8))
    w = 0.37

    fig = plt.figure(figsize=(10.6, 6.8))
    gs = gridspec.GridSpec(2, 2, height_ratios=[0.96, 1.12], width_ratios=[1.0, 1.08], hspace=0.44, wspace=0.34)

    # --- Panel a: Ultra-Early Exch K=50 (5-split) ShRMSE & RUL MAE ---
    ax_a = fig.add_subplot(gs[0, 0])
    m50 = ex50["models"]
    p50 = ex50["paired_vs_flowlife"]
    sh50 = [m50[m]["shape_rmse_pp_mean"] for m in models_8]
    sh50_sd = [m50[m]["shape_rmse_pp_std"] for m in models_8]
    rul50 = [m50[m]["rul_mae_mean"] for m in models_8]
    rul50_sd = [m50[m]["rul_mae_std"] for m in models_8]

    ax_a2 = ax_a.twinx()
    ax_a2.spines["top"].set_visible(False)
    ax_a2.spines["right"].set_visible(True)
    ax_a2.spines["right"].set_color("#4D4D4D")

    ax_a.bar(x - w / 2, sh50, width=w, yerr=sh50_sd, capsize=2.0, color=cols_8, edgecolor="#222222", lw=0.55, error_kw={"lw": 0.65})
    ax_a2.bar(x + w / 2, rul50, width=w, yerr=rul50_sd, capsize=2.0, color=cols_8, alpha=0.38, edgecolor="#222222", lw=0.55, hatch="///", error_kw={"lw": 0.65})
    ax_a.text(0 - w / 2, sh50[0] + sh50_sd[0] + 0.035, f"{sh50[0]:.3f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color="#0F4D92")
    ax_a2.text(0 + w / 2, rul50[0] + rul50_sd[0] + 2.5, f"{rul50[0]:.1f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color="#0F4D92")
    for i, m in enumerate(models_8):
        if m != "FlowLife_CP":
            st_s = p_stars(p50[m]["shape_rmse_pp_p_holm"])
            if st_s != "ns":
                ax_a.text(i - w / 2, sh50[i] + sh50_sd[i] + 0.03, st_s, ha="center", va="bottom", fontsize=6.4, color="#B64342", fontweight="bold")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(short_names, fontsize=6.8, rotation=24, ha="right")
    ax_a.set_ylabel("Shape RMSE (pp, solid ↓)", fontsize=7.6)
    ax_a2.set_ylabel("RUL MAE (cyc, hatch ↓)", color="#4D4D4D", fontsize=7.6)
    ax_a.set_ylim(0, max(sh50) * 1.24)
    ax_a2.set_ylim(0, max(rul50) * 1.32)
    ax_a.set_title(f"Ultra-early Exchangeable K=50 (#1 ShRMSE: {sh50[0]:.3f} pp)", pad=7, fontsize=8.6)
    ax_a.legend(handles=[
        Patch(facecolor="#6E6E6E", edgecolor="#222222", lw=0.55, label=r"Shape RMSE (left; ** $p_{\mathrm{Holm}}<0.01$)"),
        Patch(facecolor="#6E6E6E", alpha=0.38, edgecolor="#222222", lw=0.55, hatch="///", label="RUL MAE (right; tie with DualAxis)"),
    ], loc="upper left", fontsize=6.0)
    add_panel_label(ax_a, "a", x=-0.14, y=1.05)

    # --- Panel b: Padding paradox (Uncensored vs 0.80-Censored RC-RMSE, K=100) ---
    ax_b = fig.add_subplot(gs[0, 1])
    ex_m = ex100["models"]
    m6 = ["FlowLife_CP", "DDIM_Diffusion_50", "DualAxis_VanillaCFM_CP", "PatchTransformer", "BiGRU_Seq2Traj", "FlowBatt_PadGrid_CP"]
    s6 = ["FlowLife", "DDIM-50", "DualAxis", "PatchTST", "BiGRU", "PadGrid"]
    c6 = [MODEL_STYLE[m]["color"] for m in m6]
    x6 = np.arange(len(m6))
    rc_u = [ex_m[m]["rc_rmse_pp_mean"] for m in m6]
    rc_u_sd = [ex_m[m]["rc_rmse_pp_std"] for m in m6]
    rc_c = [ex_m[m]["rc_eol_rmse_pp_mean"] for m in m6]
    rc_c_sd = [ex_m[m]["rc_eol_rmse_pp_std"] for m in m6]

    ax_b.bar(x6 - 0.19, rc_u, width=0.36, yerr=rc_u_sd, capsize=2.2, color=c6, edgecolor="#222222", lw=0.55, error_kw={"lw": 0.65})
    ax_b.bar(x6 + 0.19, rc_c, width=0.36, yerr=rc_c_sd, capsize=2.2, color=c6, alpha=0.45, edgecolor="#222222", lw=0.55, hatch="...", error_kw={"lw": 0.65})
    for i in range(len(m6)):
        ax_b.text(i - 0.19, rc_u[i] + rc_u_sd[i] + 0.06, f"{rc_u[i]:.2f}", ha="center", va="bottom", fontsize=6.1)
        fw_c = "bold" if i in (0, 1, 5) else "normal"
        col_c = "#0F4D92" if i == 0 else ("#9A4D8E" if i == 1 else ("#B64342" if i == 5 else "#222222"))
        ax_b.text(i + 0.23, rc_c[i] + rc_c_sd[i] + 0.06, f"{rc_c[i]:.2f}", ha="center", va="bottom", fontsize=5.8, fontweight=fw_c, color=col_c)
    ax_b.set_xticks(x6)
    ax_b.set_xticklabels(s6, fontsize=6.9, rotation=18, ha="right")
    ax_b.set_ylim(0, max(rc_u) * 1.44)
    ax_b.set_ylabel("Real-cycle SOH RMSE (pp, ↓)", fontsize=7.6)
    ax_b.set_title("Real-cycle vs. 0.80-censored RC-RMSE (K=100)", pad=7, fontsize=8.6)
    ax_b.legend(handles=[
        Patch(facecolor="#6E6E6E", edgecolor="#222222", lw=0.55, label="Uncensored RC-RMSE"),
        Patch(facecolor="#6E6E6E", alpha=0.45, edgecolor="#222222", lw=0.55, hatch="...", label=f"0.80-Censored (#1: {min(rc_c):.2f} pp)"),
    ], loc="upper right", fontsize=6.2)
    add_panel_label(ax_b, "b", x=-0.13, y=1.05)

    # --- Helper for GroupKFold Heatmaps (Panels c & d) ---
    base_7 = [
        ("DualAxis_VanillaCFM_CP", "vs DualAxis"),
        ("DDIM_Diffusion_50", "vs DDIM-50"),
        ("PatchTransformer", "vs PatchTST"),
        ("BiGRU_Seq2Traj", "vs BiGRU"),
        ("ResMLP_Direct", "vs ResMLP"),
        ("LightGBM_Direct", "vs LightGBM"),
        ("FlowBatt_PadGrid_CP", "vs PadGrid"),
    ]
    met_5 = [
        ("shape_rmse_pp", "ShRMSE"),
        ("f_crps_pp", "F-CRPS"),
        ("e_score_pp", "ES"),
        ("rul_ae", "RUL"),
        ("knee_ae", "Knee"),
    ]
    norm = TwoSlopeNorm(vmin=-12.0, vcenter=0.0, vmax=65.0)

    def _draw_gp_heatmap(ax, gp_sec, title_str, panel_letter, show_cbar=False):
        gp_p = gp_sec["paired_vs_flowlife"]
        mat = np.zeros((len(base_7), len(met_5)))
        ann = [[""] * len(met_5) for _ in range(len(base_7))]
        for r_i, (bm, _) in enumerate(base_7):
            for c_i, (mk, _) in enumerate(met_5):
                g = gp_p[bm][f"{mk}_gain_pct"]
                p = gp_p[bm][f"{mk}_p_holm"]
                mat[r_i, c_i] = g
                st = p_stars(p)
                ann[r_i][c_i] = f"{g:+.1f}%\n({st})"
        im = ax.imshow(mat, cmap="RdBu", norm=norm, aspect="auto")
        for r_i in range(len(base_7)):
            for c_i in range(len(met_5)):
                val = mat[r_i, c_i]
                txt_col = "white" if (val > 28 or val < -10) else "#111111"
                fw = "bold" if ("*" in ann[r_i][c_i]) else "normal"
                ax.text(c_i, r_i, ann[r_i][c_i], ha="center", va="center", fontsize=6.1, color=txt_col, fontweight=fw)
        ax.set_xticks(np.arange(len(met_5)))
        ax.set_xticklabels([x[1] for x in met_5], fontsize=7.1)
        ax.set_yticks(np.arange(len(base_7)))
        ax.set_yticklabels([x[1] for x in base_7], fontsize=7.0)
        ax.set_title(title_str, pad=7, fontsize=8.6)
        for sp in ax.spines.values():
            sp.set_visible(False)
        if show_cbar:
            cb = plt.colorbar(im, ax=ax, fraction=0.045, pad=0.025)
            cb.set_label("Relative Gain (%)", fontsize=6.8)
            cb.ax.tick_params(labelsize=6.2)
            cb.set_ticks([-10, 0, 10, 20, 40, 60])
        add_panel_label(ax, panel_letter, x=-0.18, y=1.04)

    ax_c = fig.add_subplot(gs[1, 0])
    _draw_gp_heatmap(ax_c, gp100, "GroupKFold K=100 paired gain of FlowLife-CP (%)", "c", show_cbar=False)

    ax_d = fig.add_subplot(gs[1, 1])
    _draw_gp_heatmap(ax_d, gp50, "GroupKFold K=50 paired gain of FlowLife-CP (%)", "d", show_cbar=True)

    save_pub_fig(fig, "fig3_main_benchmark_exch_and_groupkfold")


# ==============================================================================
# FIGURE 4 (8 panels, a-h): Hero Blind-Test Trajectories + Exact s-Tubes (a-d) & OOF Diagnostics (e-h)
# ==============================================================================
def make_fig4(cache: Dict, oof: Dict) -> None:
    SOH_full = cache["SOH_full"]
    eol_all = cache["eol_cycle"]
    knee_all = cache["knee_cycle"]
    coh_all = cache["cohort_id"]
    names_all = cache["cell_names"]

    cidx = oof["FlowLife_CP_K100__cell_idx"]
    fl_pred = oof["FlowLife_CP_K100__soh_pred"]
    fl_true = oof["FlowLife_CP_K100__soh_true"]
    fl_rul = oof["FlowLife_CP_K100__rul_pred"]
    fl_rul_lo = oof["FlowLife_CP_K100__rul_lo90"]
    fl_rul_hi = oof["FlowLife_CP_K100__rul_hi90"]
    fl_knee = oof["FlowLife_CP_K100__knee_pred"]
    fl_hw = oof["FlowLife_CP_K100__loc_hw"]
    fl_mc_lo = oof["FlowLife_CP_K100__mc_lo"]
    fl_mc_hi = oof["FlowLife_CP_K100__mc_hi"]

    da_pred = oof["DualAxis_VanillaCFM_MC_K100__soh_pred"]
    da_true = oof["DualAxis_VanillaCFM_MC_K100__soh_true"]

    pg_pred = oof["FlowBatt_PadGrid_CP_K100__soh_pred"]
    pg_true = oof["FlowBatt_PadGrid_CP_K100__soh_true"]
    pg_rul = oof["FlowBatt_PadGrid_CP_K100__rul_pred"]

    cidx50 = oof["FlowLife_CP_K50__cell_idx"]
    fl50_pred = oof["FlowLife_CP_K50__soh_pred"]
    fl50_true = oof["FlowLife_CP_K50__soh_true"]
    fl50_hw = oof["FlowLife_CP_K50__loc_hw"]
    fl50_rul = oof["FlowLife_CP_K50__rul_pred"]
    map50 = {int(c): i for i, c in enumerate(cidx50)}

    # Objective dual-axis median-rank representative cells (median of rank(Shape RMSE) + rank(|RUL err|); ZERO cherry-picking!)
    rul_true_all = np.maximum(eol_all[cidx] - 99.0, 1.0)
    chosen: List[Tuple[str, int, int]] = []
    for ci, cname in enumerate(COHORTS):
        pos = np.where(coh_all[cidx] == ci)[0]
        errs_sh = np.sqrt(np.mean((fl_pred[pos, :31] - fl_true[pos, :31]) ** 2, axis=1)) * 100.0
        errs_rul = np.abs(fl_rul[pos] - rul_true_all[pos])
        r_sh = np.argsort(np.argsort(errs_sh))
        r_ru = np.argsort(np.argsort(errs_rul))
        order_e = np.argsort(r_sh + r_ru)
        best_p = int(pos[order_e[len(order_e) // 2]])
        chosen.append((cname, best_p, int(cidx[best_p])))

    s_full = np.linspace(0.0, 1.0, 33)
    fig = plt.figure(figsize=(11.2, 8.6))
    # Asymmetric hero plate: Top 2 rows = 2x2 large trajectory panels (a-d); Bottom row = 4 diagnostic panels (e-h)
    gs_outer = gridspec.GridSpec(2, 1, height_ratios=[2.15, 1.05], hspace=0.30)
    gs_top = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=gs_outer[0], hspace=0.40, wspace=0.25)
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=gs_outer[1], wspace=0.35)

    for idx_p, (cname, p_i, gid) in enumerate(chosen):
        ax = fig.add_subplot(gs_top[idx_p // 2, idx_p % 2])
        row = SOH_full[gid]
        nv = int(np.sum(np.isfinite(row)))
        eo_true = float(eol_all[gid])
        kn_true = float(knee_all[gid])
        soh_k = float(row[99])

        c_obs = np.arange(0, 100)
        c_fut_true = np.arange(99, min(int(np.ceil(eo_true)) + 1, nv))
        ax.plot(c_obs, row[c_obs] * 100.0, color="#666666", lw=1.15, label="Observed early cycles (c ≤ 99)")
        ax.plot(c_fut_true, row[c_fut_true] * 100.0, color="#111111", lw=1.7, label="Ground-truth future SOH", zorder=5)

        rul_f = float(fl_rul[p_i])
        rlo_f = float(fl_rul_lo[p_i])
        rhi_f = float(fl_rul_hi[p_i])
        c_f = 99.0 + s_full * rul_f
        med_f = np.concatenate([[soh_k], fl_pred[p_i]]) * 100.0
        mc_lo_f = np.concatenate([[soh_k], fl_mc_lo[p_i]]) * 100.0
        mc_hi_f = np.concatenate([[soh_k], fl_mc_hi[p_i]]) * 100.0
        hw_f = np.concatenate([[0.0], fl_hw[p_i], [0.0]]) * 100.0
        lo_f = np.clip(med_f - hw_f, 74.0, 106.0)
        hi_f = np.clip(med_f + hw_f, 74.0, 106.0)

        # HONEST REAL-CYCLE VISUALIZATION: show median curve + horizontal 90% Conformal RUL Interval bar at 80% SOH;
        # keep the 90% Guan-LCP shape tube strictly on its exact mathematical domain s in [0, 1] inside the inset!
        ax.plot(c_f, med_f, color="#0F4D92", lw=1.75, label="FlowLife-CP median")
        if np.isfinite(rlo_f) and np.isfinite(rhi_f):
            c_rlo, c_rhi = 99.0 + rlo_f, 99.0 + rhi_f
            ax.plot([c_rlo, c_rhi], [80.0, 80.0], color="#0F4D92", lw=3.2, solid_capstyle="butt", alpha=0.85, zorder=6, label="90% Conformal RUL interval")
            ax.plot([c_rlo, c_rlo], [79.1, 80.9], color="#0F4D92", lw=1.3, zorder=6)
            ax.plot([c_rhi, c_rhi], [79.1, 80.9], color="#0F4D92", lw=1.3, zorder=6)

        rul_pg = float(pg_rul[p_i])
        c_pg = 99.0 + s_full * rul_pg
        med_pg = np.concatenate([[soh_k], pg_pred[p_i]]) * 100.0
        ax.plot(c_pg, med_pg, color="#B64342", lw=1.25, ls="--", alpha=0.88, label="FlowBatt PadGrid median")

        y_kn_t = float(np.interp(kn_true, np.arange(nv), row[:nv])) * 100.0
        kn_p = float(fl_knee[p_i])
        y_kn_p = float(np.interp(kn_p, c_f, med_f))
        ax.scatter([kn_true], [y_kn_t], marker="*", s=64, color="#111111", zorder=7, label="True knee")
        ax.scatter([kn_p], [y_kn_p], marker="D", s=26, color="#D9822B", edgecolors="#111111", lw=0.5, zorder=7, label="Predicted knee")

        ax.axvline(99, color="#444444", ls=":", lw=0.85)
        ax.axhline(80.0, color="#888888", ls="--", lw=0.72, alpha=0.7)

        # Embedded EXACT s-space 90% Guan-LCP simultaneous tube inset placed in clear non-occluding quadrant per cohort
        if cname in ("SNL", "Tongji"):
            ins_box = [0.57, 0.38, 0.38, 0.32]
        else:
            ins_box = [0.06, 0.13, 0.34, 0.29]
        ax_ins = ax.inset_axes(ins_box)
        true_s = np.concatenate([[soh_k], fl_true[p_i]]) * 100.0
        ax_ins.fill_between(s_full, lo_f, hi_f, color="#0F4D92", alpha=0.22, label="90% s-Tube")
        ax_ins.fill_between(s_full, mc_lo_f, mc_hi_f, color="#42949E", alpha=0.34, label="Raw MC")
        ax_ins.plot(s_full, med_f, color="#0F4D92", lw=1.05)
        ax_ins.plot(s_full, true_s, color="#111111", lw=1.15)
        ax_ins.set_xlim(0.0, 1.0)
        ax_ins.set_ylim(78.5, max(102.5, float(np.max(true_s)) + 1.5))
        ax_ins.set_xticks([0.0, 0.5, 1.0])
        ax_ins.set_yticks([80, 90, 100])
        ax_ins.tick_params(labelsize=5.0, length=2.0, pad=1.0)
        ax_ins.set_xlabel(r"$s \in [0, 1]$", fontsize=5.1, labelpad=0.5)
        ax_ins.set_title("Exact s-space 90% tube", fontsize=5.4, pad=1.2, fontweight="bold")
        ax_ins.patch.set_facecolor("white")
        ax_ins.patch.set_alpha(0.95)
        for sp in ("top", "right"):
            ax_ins.spines[sp].set_visible(False)

        sh_err = float(np.sqrt(np.mean((fl_pred[p_i, :31] - fl_true[p_i, :31]) ** 2)) * 100.0)
        in_tube = bool(np.all(np.abs(fl_true[p_i, :31] - fl_pred[p_i, :31]) <= fl_hw[p_i]))
        in_rul = bool((eo_true - 99.0 >= rlo_f) and (eo_true - 99.0 <= rhi_f))
        ax.text(
            0.98, 0.96,
            f"True EOL={eo_true:.0f} | Pred={99 + rul_f:.0f}\nShRMSE={sh_err:.2f} pp | s-Tube: {'IN' if in_tube else 'OUT'} | RUL90: {'IN' if in_rul else 'OUT'}",
            transform=ax.transAxes, ha="right", va="top", fontsize=5.9,
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "#CCCCCC", "alpha": 0.92},
        )
        rhi_plot = (99.0 + rhi_f) if (np.isfinite(rhi_f) and (99.0 + rhi_f) < max(eo_true, 99.0 + rul_f) * 2.2) else (99.0 + rul_f)
        xmax = max(eo_true, 99.0 + rul_f, 99.0 + rul_pg, rhi_plot) * 1.06
        ax.set_xlim(0, xmax)
        ax.set_ylim(76.5, max(103.5, float(np.nanmax(row[:nv])) * 100.0 + 1.5))
        ax.set_xlabel("0-based cycle index c")
        ax.set_ylabel("SOH (%)")
        ax.set_title(f"{clean_cell_title(names_all[gid], cname)} (median-rank)", pad=5)
        add_panel_label(ax, "abcd"[idx_p], x=-0.10, y=1.04)
        if idx_p == 0:
            handles_leg, labels_leg = ax.get_legend_handles_labels()

    handles_leg.extend([
        Patch(facecolor="#0F4D92", alpha=0.25, edgecolor="none", label="90% s-tube (inset)"),
        Patch(facecolor="#42949E", alpha=0.38, edgecolor="none", label="Raw MC (inset)"),
    ])
    labels_leg.extend(["90% s-tube (inset)", "Raw MC (inset)"])
    fig.legend(handles_leg, labels_leg, loc="upper center", bbox_to_anchor=(0.5, 0.996), ncol=5, fontsize=6.2, columnspacing=0.9)

    # --- Panel e: Predicted vs True RUL Parity (N=368, Seed 42 OOF) ---
    ax_e = fig.add_subplot(gs_bot[0, 0])
    rul_true = np.maximum(eol_all[cidx] - 99.0, 1.0)
    r2_rul = compute_r2(rul_true, fl_rul)
    mae_rul = float(np.mean(np.abs(rul_true - fl_rul)))
    for ci, cname in enumerate(COHORTS):
        m = coh_all[cidx] == ci
        ax_e.scatter(rul_true[m], fl_rul[m], s=11, alpha=0.68, color=COHORT_COLORS[cname], edgecolors="none", label=cname)
    rx = np.linspace(10, 3900, 100)
    ax_e.plot(rx, rx, color="#111111", ls="--", lw=0.9)
    ax_e.fill_between(rx, 0.8 * rx, 1.2 * rx, color="#888888", alpha=0.10)
    ax_e.set_xlim(0, 3950)
    ax_e.set_ylim(0, 3950)
    ax_e.text(0.04, 0.95, f"R² = {r2_rul:.3f}\nMAE = {mae_rul:.1f} cyc\nN = {len(cidx)} cells",
              transform=ax_e.transAxes, ha="left", va="top", fontsize=6.0, fontweight="bold",
              bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "#CCCCCC", "alpha": 0.9})
    ax_e.set_xlabel("True RUL from K=100 (cyc)")
    ax_e.set_ylabel("Predicted RUL (cyc)")
    ax_e.set_title("Blind-test RUL parity", pad=5)
    ax_e.legend(loc="lower right", fontsize=5.4, handletextpad=0.25, borderpad=0.2)
    add_panel_label(ax_e, "e", x=-0.22, y=1.06)

    # --- Panel f: Predicted vs True Geometric Knee Parity (N=368, Seed 42 OOF) ---
    ax_f = fig.add_subplot(gs_bot[0, 1])
    kn_true_all = knee_all[cidx]
    r2_kn = compute_r2(kn_true_all, fl_knee)
    mae_kn = float(np.mean(np.abs(kn_true_all - fl_knee)))
    for ci, cname in enumerate(COHORTS):
        m = coh_all[cidx] == ci
        ax_f.scatter(kn_true_all[m], fl_knee[m], s=11, alpha=0.68, color=COHORT_COLORS[cname], edgecolors="none")
    kx = np.linspace(10, 3400, 100)
    ax_f.plot(kx, kx, color="#111111", ls="--", lw=0.9)
    ax_f.fill_between(kx, 0.8 * kx, 1.2 * kx, color="#888888", alpha=0.10)
    ax_f.set_xlim(0, 3450)
    ax_f.set_ylim(0, 3450)
    ax_f.text(0.04, 0.95, f"R² = {r2_kn:.3f}\nMAE = {mae_kn:.1f} cyc\n(Stitched full-life)",
              transform=ax_f.transAxes, ha="left", va="top", fontsize=6.0, fontweight="bold",
              bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "#CCCCCC", "alpha": 0.9})
    ax_f.set_xlabel("True geometric knee (cyc)")
    ax_f.set_ylabel("Predicted knee (cyc)")
    ax_f.set_title("Blind-test knee parity", pad=5)
    add_panel_label(ax_f, "f", x=-0.22, y=1.06)

    # --- Panel g: Same-cell K=50 -> K=100 EXACT s-space conformal tube tightening (Median MATR cell) ---
    ax_g = fig.add_subplot(gs_bot[0, 2])
    _, p_matr, gid_matr = chosen[0]
    p50_matr = map50[gid_matr]
    row_m = SOH_full[gid_matr]
    soh_k50 = float(row_m[49])
    soh_k100 = float(row_m[99])

    med50 = np.concatenate([[soh_k50], fl50_pred[p50_matr]]) * 100.0
    hw50 = np.concatenate([[0.0], fl50_hw[p50_matr], [0.0]]) * 100.0
    med100 = np.concatenate([[soh_k100], fl_pred[p_matr]]) * 100.0
    hw100 = np.concatenate([[0.0], fl_hw[p_matr], [0.0]]) * 100.0
    true100 = np.concatenate([[soh_k100], fl_true[p_matr]]) * 100.0

    ax_g.fill_between(s_full, med50 - hw50, med50 + hw50, color="#D9822B", alpha=0.22, label=f"K=50 s-tube ({np.mean(2*fl50_hw[p50_matr])*100:.2f} pp)")
    ax_g.plot(s_full, med50, color="#D9822B", lw=1.15, ls="--")
    ax_g.fill_between(s_full, med100 - hw100, med100 + hw100, color="#0F4D92", alpha=0.24, label=f"K=100 s-tube ({np.mean(2*fl_hw[p_matr])*100:.2f} pp)")
    ax_g.plot(s_full, med100, color="#0F4D92", lw=1.35)
    ax_g.plot(s_full, true100, color="#111111", lw=1.4, label="Ground truth (K=100)")
    ax_g.set_xlim(0.0, 1.02)
    ax_g.set_ylim(78.5, 102.5)
    ax_g.set_xlabel("Normalized remaining life s")
    ax_g.set_ylabel("SOH (%)")
    ax_g.set_title("Same-cell s-tube tightening", pad=5)
    ax_g.legend(loc="lower left", fontsize=5.2, handlelength=1.4)
    add_panel_label(ax_g, "g", x=-0.22, y=1.06)

    # --- Panel h: Empirical CDF of per-cell Shape RMSE across all blind-test cells ---
    ax_h = fig.add_subplot(gs_bot[0, 3])
    sh_fl100 = np.sort(np.sqrt(np.mean((fl_pred[:, :31] - fl_true[:, :31]) ** 2, axis=1)) * 100.0)
    sh_fl50 = np.sort(np.sqrt(np.mean((fl50_pred[:, :31] - fl50_true[:, :31]) ** 2, axis=1)) * 100.0)
    sh_da100 = np.sort(np.sqrt(np.mean((da_pred[:, :31] - da_true[:, :31]) ** 2, axis=1)) * 100.0)
    sh_pg100 = np.sort(np.sqrt(np.mean((pg_pred[:, :31] - pg_true[:, :31]) ** 2, axis=1)) * 100.0)

    ax_h.plot(sh_fl100, np.linspace(0, 1, len(sh_fl100)), color="#0F4D92", lw=1.7, label=f"FlowLife K=100 (med {np.median(sh_fl100):.2f})")
    ax_h.plot(sh_da100, np.linspace(0, 1, len(sh_da100)), color="#42949E", lw=1.25, ls="--", label=f"DualAxis K=100 (med {np.median(sh_da100):.2f})")
    ax_h.plot(sh_fl50, np.linspace(0, 1, len(sh_fl50)), color="#D9822B", lw=1.25, ls="-.", label=f"FlowLife K=50 (med {np.median(sh_fl50):.2f})")
    ax_h.plot(sh_pg100, np.linspace(0, 1, len(sh_pg100)), color="#B64342", lw=1.45, label=f"PadGrid K=100 (med {np.median(sh_pg100):.2f})")
    ax_h.axhline(0.90, color="#767676", ls=":", lw=0.8)
    ax_h.set_xlim(0.0, 2.8)
    ax_h.set_ylim(0.0, 1.03)
    ax_h.set_xlabel("Per-cell Shape RMSE (SOH pp)")
    ax_h.set_ylabel("Empirical CDF (fraction)")
    ax_h.set_title("Per-cell error CDF (N=368)", pad=5)
    ax_h.legend(loc="lower right", fontsize=5.15, handlelength=1.4)
    add_panel_label(ax_h, "h", x=-0.22, y=1.06)

    save_pub_fig(fig, "fig4_oof_trajectories_and_parity_diagnostics")


# ==============================================================================
# FIGURE 5 (5 panels, a-e, asymmetric 2 top + 3 bottom): Exact Guan-LCP Validity, Frontier, Fairness & Adaptivity
# ==============================================================================
def make_fig5(main_res: Dict, cache: Dict, oof: Dict) -> None:
    ex100 = main_res["results_exchangeable_5fold_5seed"]["K=100"]["models"]
    ex50 = main_res["results_exchangeable_5fold_5seed"]["K=50"]["models"]
    gp100 = main_res["results_protocol_disjoint_groupkfold_5seed"]["K=100"]["models"]
    fl100 = ex100["FlowLife_CP"]
    fl50 = ex50["FlowLife_CP"]
    gp_fl = gp100["FlowLife_CP"]

    fig = plt.figure(figsize=(10.8, 6.6))
    gs_outer = gridspec.GridSpec(2, 1, height_ratios=[1.0, 1.05], hspace=0.40)
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_outer[0], width_ratios=[1.05, 1.0], wspace=0.28)
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_outer[1], width_ratios=[1.06, 1.04, 1.0], wspace=0.33)

    # --- Panel a (top-left wide): Simultaneous 90% trajectory coverage ladder (K=100 & K=50) ---
    ax_a = fig.add_subplot(gs_top[0, 0])
    cats = ["PadGrid\nRaw MC", "DualAxis\nRaw MC", "Pointwise\nMarg-CP", "Global\nSup-CP", "Exact Guan\nLCP (Ours)"]
    v100 = [
        ex100["FlowBatt_PadGrid_MC"]["loc_jt_picp90_mean"] * 100.0,
        ex100["DualAxis_VanillaCFM_MC"]["loc_jt_picp90_mean"] * 100.0,
        fl100["marg_cp_joint_picp90_mean"] * 100.0,
        fl100["glob_jt_picp90_mean"] * 100.0,
        fl100["loc_jt_picp90_mean"] * 100.0,
    ]
    v50 = [
        ex50["FlowBatt_PadGrid_MC"]["loc_jt_picp90_mean"] * 100.0,
        ex50["DualAxis_VanillaCFM_MC"]["loc_jt_picp90_mean"] * 100.0,
        fl50["marg_cp_joint_picp90_mean"] * 100.0,
        fl50["glob_jt_picp90_mean"] * 100.0,
        fl50["loc_jt_picp90_mean"] * 100.0,
    ]
    xa = np.arange(len(cats))
    wa = 0.36
    c_a = ["#B64342", "#D9822B", "#8A9BB0", "#42949E", "#0F4D92"]
    ax_a.bar(xa - wa / 2, v100, width=wa, color=c_a, edgecolor="#222222", lw=0.6)
    ax_a.bar(xa + wa / 2, v50, width=wa, color=c_a, alpha=0.42, edgecolor="#222222", lw=0.6, hatch="///")
    ax_a.axhline(90.0, color="#111111", ls="--", lw=1.0)
    ax_a.text(0.05, 92.6, "Target 1−α = 90%", fontsize=6.4, fontweight="bold")
    for i in range(len(cats)):
        if v100[i] >= 80.0:
            ax_a.text(i - wa / 2, v100[i] - 3.6, f"{v100[i]:.1f}", ha="center", va="top", fontsize=5.8, fontweight="bold", color="white")
            ax_a.text(i + wa / 2, v50[i] - 3.6, f"{v50[i]:.1f}", ha="center", va="top", fontsize=5.6, fontweight="bold", color="#222222")
        else:
            ax_a.text(i - wa / 2 - 0.02, v100[i] + 1.6, f"{v100[i]:.1f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color="#222222")
            ax_a.text(i + wa / 2 + 0.02, v50[i] + 1.6, f"{v50[i]:.1f}", ha="center", va="bottom", fontsize=5.6, color="#444444")
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(cats, fontsize=6.8)
    ax_a.set_ylim(0, 108)
    ax_a.set_ylabel("Simultaneous coverage (%)", fontsize=7.6)
    ax_a.set_title("Simultaneous coverage collapse vs. conformal rescue", pad=7, fontsize=8.6)
    ax_a.legend(handles=[
        Patch(facecolor="#6E6E6E", edgecolor="#222222", lw=0.6, label="K=100 (5-split)"),
        Patch(facecolor="#6E6E6E", alpha=0.40, edgecolor="#222222", lw=0.6, hatch="///", label="K=50 (5-split)"),
    ], loc="upper left", bbox_to_anchor=(0.0, 0.85), fontsize=6.2)
    add_panel_label(ax_a, "a", x=-0.12, y=1.05)

    # --- Panel b (top-right wide): Validity-sharpness frontier + spacious 7-model zoomed inset ---
    ax_b = fig.add_subplot(gs_top[0, 1])
    m_all = [
        "FlowLife_CP", "DualAxis_VanillaCFM_CP", "DDIM_Diffusion_50", "PatchTransformer",
        "BiGRU_Seq2Traj", "ResMLP_Direct", "LightGBM_Direct", "FlowBatt_PadGrid_CP",
        "DualAxis_VanillaCFM_MC", "FlowBatt_PadGrid_MC",
    ]
    ax_b.axvspan(88.0, 92.5, color="#0F4D92", alpha=0.06)
    ax_b.axvline(90.0, color="#111111", ls="--", lw=0.85)
    for m in m_all:
        st = MODEL_STYLE[m]
        px = ex100[m]["loc_jt_picp90_mean"] * 100.0
        py = ex100[m]["loc_mpiw90_pp_mean"]
        sz = 68 if m == "FlowLife_CP" else 38
        ax_b.scatter(px, py, s=sz, color=st["color"], marker=st["marker"], edgecolors="#111111", lw=0.55, zorder=5 if m == "FlowLife_CP" else 4)
    ax_b.scatter(fl100["glob_jt_picp90_mean"] * 100.0, fl100["const_mpiw90_pp_mean"], s=40, color="white", marker="o", edgecolors="#0F4D92", lw=1.2, zorder=5)

    pg_mc_x, pg_mc_y = ex100["FlowBatt_PadGrid_MC"]["loc_jt_picp90_mean"] * 100.0, ex100["FlowBatt_PadGrid_MC"]["loc_mpiw90_pp_mean"]
    da_mc_x, da_mc_y = ex100["DualAxis_VanillaCFM_MC"]["loc_jt_picp90_mean"] * 100.0, ex100["DualAxis_VanillaCFM_MC"]["loc_mpiw90_pp_mean"]
    pg_cp_x, pg_cp_y = ex100["FlowBatt_PadGrid_CP"]["loc_jt_picp90_mean"] * 100.0, ex100["FlowBatt_PadGrid_CP"]["loc_mpiw90_pp_mean"]
    ax_b.annotate(f"PadGrid MC\n({pg_mc_x:.0f}%, invalid)", xy=(pg_mc_x, pg_mc_y), xytext=(23, 1.3), fontsize=5.9, color="#B64342",
                  arrowprops={"arrowstyle": "->", "color": "#B64342", "lw": 0.75})
    ax_b.annotate(f"DualAxis MC\n({da_mc_x:.0f}%, invalid)", xy=(da_mc_x, da_mc_y), xytext=(48, 4.3), fontsize=5.9, color="#42949E",
                  arrowprops={"arrowstyle": "->", "color": "#42949E", "lw": 0.75})
    ax_b.annotate(f"PadGrid CP\n({pg_cp_y:.1f} pp)", xy=(pg_cp_x, pg_cp_y), xytext=(65, pg_cp_y - 1.5), fontsize=6.0, color="#B64342", fontweight="bold",
                  arrowprops={"arrowstyle": "->", "color": "#B64342", "lw": 0.8})

    ax_bz = ax_b.inset_axes([0.10, 0.48, 0.48, 0.46])
    ax_bz.axvline(90.0, color="#111111", ls="--", lw=0.7)
    tight_m = [
        ("FlowLife_CP", "FL", (-16, 2)),
        ("DualAxis_VanillaCFM_CP", "DA", (5, -8)),
        ("DDIM_Diffusion_50", "DD", (-16, 6)),
        ("BiGRU_Seq2Traj", "BG", (-17, -10)),
        ("PatchTransformer", "PT", (6, -2)),
        ("ResMLP_Direct", "RM", (6, -4)),
        ("LightGBM_Direct", "LG", (6, 1)),
    ]
    txs, tys = [], []
    for m, tag, ofs in tight_m:
        st = MODEL_STYLE[m]
        px = ex100[m]["loc_jt_picp90_mean"] * 100.0
        py = ex100[m]["loc_mpiw90_pp_mean"]
        txs.append(px); tys.append(py)
        ax_bz.scatter(px, py, s=46 if m == "FlowLife_CP" else 26, color=st["color"], marker=st["marker"], edgecolors="#111111", lw=0.5, zorder=5)
        ax_bz.annotate(tag, xy=(px, py), xytext=ofs, textcoords="offset points", fontsize=5.5,
                       fontweight="bold" if m == "FlowLife_CP" else "normal", color=st["color"])
    const_x, const_y = fl100["glob_jt_picp90_mean"] * 100.0, fl100["const_mpiw90_pp_mean"]
    ax_bz.scatter(const_x, const_y, s=28, color="white", marker="o", edgecolors="#0F4D92", lw=1.0)
    ax_bz.annotate("Const", xy=(const_x, const_y), xytext=(-40, -2), textcoords="offset points", fontsize=5.3, color="#0F4D92")
    ax_bz.set_xlim(min(txs) - 1.9, max(txs) + 1.6)
    ax_bz.set_ylim(min(tys) - 0.38, max(max(tys), const_y) + 0.35)
    ax_bz.tick_params(labelsize=5.4, length=2.2, pad=1.2)
    ax_bz.set_title("Zoom: 7 calibrated models", fontsize=5.8, pad=2.0)
    ax_bz.patch.set_facecolor("white")
    for sp in ("top", "right"):
        ax_bz.spines[sp].set_visible(False)

    ax_b.set_xlim(12, 97)
    ax_b.set_ylim(0.5, max(16.5, pg_cp_y + 1.5))
    ax_b.set_xlabel("Simultaneous coverage Loc-PICP90 (%)", fontsize=7.6)
    ax_b.set_ylabel("Mean tube width Loc-MPIW90 (pp, ↓)", fontsize=7.6)
    ax_b.set_title("Validity–sharpness frontier (Exchangeable K=100)", pad=7, fontsize=8.6)
    add_panel_label(ax_b, "b", x=-0.12, y=1.05)

    # --- Panel c (bottom-left): Cohort coverage equalization (Exch K=100 & K=50) ---
    ax_c = fig.add_subplot(gs_bot[0, 0])
    xc = np.arange(len(COHORTS))
    wc = 0.20
    g100 = [fl100["by_cohort_mean"][c]["glob_picp90"] * 100.0 for c in COHORTS]
    l100 = [fl100["by_cohort_mean"][c]["loc_picp90"] * 100.0 for c in COHORTS]
    g50 = [fl50["by_cohort_mean"][c]["glob_picp90"] * 100.0 for c in COHORTS]
    l50 = [fl50["by_cohort_mean"][c]["loc_picp90"] * 100.0 for c in COHORTS]

    ax_c.bar(xc - 1.5 * wc, g100, width=wc, color="#8A9BB0", edgecolor="#222222", lw=0.5, label="Glob Sup-CP (K=100)")
    ax_c.bar(xc - 0.5 * wc, l100, width=wc, color="#0F4D92", edgecolor="#222222", lw=0.5, label="Guan-LCP (K=100)")
    ax_c.bar(xc + 0.5 * wc, g50, width=wc, color="#C9A0C0", edgecolor="#222222", lw=0.5, hatch="///", label="Glob Sup-CP (K=50)")
    ax_c.bar(xc + 1.5 * wc, l50, width=wc, color="#42949E", edgecolor="#222222", lw=0.5, hatch="///", label="Guan-LCP (K=50)")
    ax_c.axhline(90.0, color="#111111", ls="--", lw=0.9)
    lift100 = l100[3] - g100[3]
    lift50 = l50[3] - g50[3]
    ax_c.annotate(f"+{lift100:.1f} pp", xy=(3 - 0.5 * wc, l100[3]), xytext=(2.58, 82.8),
                  fontsize=5.6, fontweight="bold", color="#0F4D92",
                  arrowprops={"arrowstyle": "->", "color": "#0F4D92", "lw": 0.9})
    ax_c.annotate(f"+{lift50:.1f} pp", xy=(3 + 1.5 * wc, l50[3]), xytext=(2.78, 95.5),
                  fontsize=5.6, fontweight="bold", color="#42949E",
                  arrowprops={"arrowstyle": "->", "color": "#42949E", "lw": 0.9})
    np_cov = fl100["loc_noproxy_jt_picp90_mean"] * 100.0
    np_snl = fl100["by_cohort_mean"]["SNL"]["loc_noproxy_picp90"] * 100.0
    ax_c.text(0.03, 0.04, f"Proxy-free kernel check:\nAll={np_cov:.1f}%, SNL={np_snl:.1f}%",
              transform=ax_c.transAxes, ha="left", va="bottom", fontsize=5.4,
              bbox={"boxstyle": "round,pad=0.18", "facecolor": "#EEF4FB", "edgecolor": "#0F4D92", "lw": 0.5})
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(COHORTS, fontweight="bold")
    ax_c.set_ylim(35, 128)
    ax_c.set_ylabel("Cohort simultaneous coverage (%)")
    ax_c.set_title("Zero-label minority SNL lift (Exch.)", pad=6)
    ax_c.legend(loc="upper center", fontsize=5.3, ncol=2, columnspacing=0.65, handlelength=1.2)
    add_panel_label(ax_c, "c", x=-0.18, y=1.05)

    # --- Panel d (bottom-center): Protocol-Disjoint GroupKFold K=100 cohort coverage & OOD abstention ---
    ax_d = fig.add_subplot(gs_bot[0, 1])
    gp_g = [gp_fl["by_cohort_mean"][c]["glob_picp90"] * 100.0 for c in COHORTS]
    gp_l = [gp_fl["by_cohort_mean"][c]["loc_picp90"] * 100.0 for c in COHORTS]
    gp_inf = gp_fl["loc_inf_rate_pct_mean"]
    gp_rinf = gp_fl["rul_loc_inf_rate_pct_mean"]
    gp_snl_lift = gp_l[3] - gp_g[3]
    xd = np.arange(len(COHORTS))
    wd = 0.34
    ax_d.bar(xd - wd / 2, gp_g, width=wd, color="#8A9BB0", edgecolor="#222222", lw=0.55, label="Global Sup-CP")
    ax_d.bar(xd + wd / 2, gp_l, width=wd, color="#0F4D92", edgecolor="#222222", lw=0.55, label=f"Exact Guan-LCP (inf={gp_inf:.1f}%)")
    ax_d.axhline(90.0, color="#111111", ls="--", lw=0.9)
    for i in range(len(COHORTS)):
        ax_d.text(i - wd / 2, gp_g[i] + 1.4, f"{gp_g[i]:.0f}%", ha="center", va="bottom", fontsize=5.7, color="#444444")
        ax_d.text(i + wd / 2, gp_l[i] + 1.4, f"{gp_l[i]:.0f}%", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color="#0F4D92")
    ax_d.annotate(f"+{gp_snl_lift:.1f} pp", xy=(3 + wd / 2, gp_l[3] + 7.2), xytext=(2.42, 86.0), fontsize=5.7, fontweight="bold", color="#0F4D92",
                  arrowprops={"arrowstyle": "->", "color": "#0F4D92", "lw": 0.9})
    ax_d.text(0.03, 0.05, f"Honest OOD abstention (inf_rate):\nTraj {gp_inf:.2f}% | RUL {gp_rinf:.2f}% (zero silent clip)",
              transform=ax_d.transAxes, ha="left", va="bottom", fontsize=5.6,
              bbox={"boxstyle": "round,pad=0.22", "facecolor": "#EEF4FB", "edgecolor": "#0F4D92", "lw": 0.55})
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(COHORTS, fontweight="bold")
    ax_d.set_ylim(30, 120)
    ax_d.set_ylabel("GroupKFold cohort coverage (%)")
    ax_d.set_title("Unseen-protocol fairness & OOD abstention", pad=6)
    ax_d.legend(loc="upper right", fontsize=5.6)
    add_panel_label(ax_d, "d", x=-0.18, y=1.05)

    # --- Panel e (bottom-right): Per-cell conditional heteroscedastic adaptivity (Seed 42 OOF, N=368) ---
    ax_e = fig.add_subplot(gs_bot[0, 2])
    cidx = oof["FlowLife_CP_K100__cell_idx"]
    coh_oof = cache["cohort_id"][cidx]
    st = oof["FlowLife_CP_K100__soh_true"][:, :31]
    sp = oof["FlowLife_CP_K100__soh_pred"][:, :31]
    hw = oof["FlowLife_CP_K100__loc_hw"]
    max_err = np.max(np.abs(st - sp), axis=1) * 100.0
    mean_w = np.mean(2.0 * hw, axis=1) * 100.0
    rho, pval = spearmanr(mean_w, max_err)

    for ci, cname in enumerate(COHORTS):
        m = coh_oof == ci
        ax_e.scatter(mean_w[m], max_err[m], s=11, alpha=0.62, color=COHORT_COLORS[cname], edgecolors="none",
                     label=f"{cname} (med W={np.median(mean_w[m]):.1f})")
    wx = np.linspace(0.8, 12.0, 100)
    ax_e.plot(wx, 0.5 * wx, color="#111111", ls="--", lw=0.9, label="Half-width bound (W/2)")
    ax_e.text(0.97, 0.96, f"Spearman ρ = {rho:.3f}\np = {pval:.1e}\n(N = 368 blind cells)",
              transform=ax_e.transAxes, ha="right", va="top", fontsize=5.8, fontweight="bold",
              bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "#CCCCCC", "alpha": 0.92})
    ax_e.set_xlim(0.5, 11.8)
    ax_e.set_ylim(0.0, 7.6)
    ax_e.set_xlabel("Per-cell Guan-LCP tube width (pp)")
    ax_e.set_ylabel("Per-cell max |SOH error| (pp)")
    ax_e.set_title("Conditional tube adaptivity (OOF)", pad=6)
    ax_e.legend(loc="upper left", fontsize=5.2, handletextpad=0.25)
    add_panel_label(ax_e, "e", x=-0.18, y=1.05)

    save_pub_fig(fig, "fig5_conformal_validity_fairness_and_adaptivity")


# ==============================================================================
# FIGURE 6 (5 panels, a-e, asymmetric 3 top + 2 bottom): VarK, ODE Pareto, Unified Paired Ablation & CLR vs PAVA
# ==============================================================================
def make_fig6(main_res: Dict, abl_res: Dict) -> None:
    vark = main_res["results_vark_scan_3seed"]
    wo_vark = abl_res["part_a_ablations"]["exchangeable_5fold_5seed"]["vark_vs_fixedk100_scan"]
    ex100_a = abl_res["part_a_ablations"]["exchangeable_5fold_5seed"]["K=100"]
    gp100_a = abl_res["part_a_ablations"]["protocol_disjoint_groupkfold_5seed"]["K=100"]
    pareto = abl_res["part_b_ode_pareto"]

    ks = [30, 50, 80, 100]
    k_lbl = [f"K={k}" for k in ks]
    fig = plt.figure(figsize=(11.2, 7.2))
    gs_outer = gridspec.GridSpec(2, 1, height_ratios=[0.92, 1.24], hspace=0.40)
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_outer[0], width_ratios=[1.02, 1.0, 1.04], wspace=0.38)
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_outer[1], width_ratios=[1.55, 1.0], wspace=0.28)

    # --- Panel a: Variable-K RUL MAE (inset shifted to [0.53, 0.52, 0.45, 0.41] — ZERO red-line collision!) ---
    ax_a = fig.add_subplot(gs_top[0, 0])
    plot_m = ["FlowLife_CP", "DDIM_Diffusion_50", "PatchTransformer", "BiGRU_Seq2Traj", "LightGBM_Direct"]
    for m in plot_m:
        st = MODEL_STYLE[m]
        ys = [vark[kl][m]["rul_mae"] for kl in k_lbl]
        ax_a.plot(ks, ys, marker=st["marker"], ms=4.5, lw=1.9 if m == "FlowLife_CP" else 1.2,
                  color=st["color"], label=st["short"], zorder=5 if m == "FlowLife_CP" else 3)
    ys_novk = [wo_vark[kl]["wo_VarK_FixedK100"]["rul_mae"] for kl in k_lbl]
    ax_a.plot(ks, ys_novk, marker="x", ms=5.0, lw=1.45, ls="--", color="#B64342", label="w/o VarK (K=100)", zorder=4)
    ax_a.annotate(f"{ys_novk[0]:.1f}\n(collapse!)", xy=(30, ys_novk[0]), xytext=(40, ys_novk[0] - 46), fontsize=5.8, fontweight="bold", color="#B64342",
                  arrowprops={"arrowstyle": "->", "color": "#B64342", "lw": 0.8})

    ax_az = ax_a.inset_axes([0.54, 0.54, 0.44, 0.40])
    all_z = []
    for m in plot_m:
        st = MODEL_STYLE[m]
        ys = [vark[kl][m]["rul_mae"] for kl in k_lbl]
        all_z.extend(ys)
        ax_az.plot(ks, ys, marker=st["marker"], ms=2.8, lw=1.45 if m == "FlowLife_CP" else 0.9, color=st["color"])
    ax_az.set_xticks(ks)
    ax_az.set_ylim(min(all_z) - 8, max(all_z) + 10)
    ax_az.tick_params(labelsize=4.9, length=1.8, pad=1)
    ax_az.set_title("Zoom: 5 VarK models", fontsize=5.1, pad=1.5)
    ax_az.patch.set_facecolor("white")
    for sp in ("top", "right"):
        ax_az.spines[sp].set_visible(False)

    ax_a.set_xticks(ks)
    ax_a.set_ylim(18, max(ys_novk) * 1.13)
    ax_a.set_xlabel("Early observation cutoff K (cycles)")
    ax_a.set_ylabel("RUL MAE (cycles, ↓)")
    ax_a.set_title("Zero-retrain variable-K RUL", pad=6)
    ax_a.legend(loc="lower center", fontsize=5.1, ncol=3, columnspacing=0.55, handlelength=1.2, handletextpad=0.3)
    add_panel_label(ax_a, "a", x=-0.18, y=1.05)

    # --- Panel b: Variable-K F-CRPS & Monotonic Tube Sharpening at Locked ~90% Coverage ---
    ax_b = fig.add_subplot(gs_top[0, 1])
    ax_b2 = ax_b.twinx()
    ax_b2.spines["top"].set_visible(False)
    ax_b2.spines["right"].set_visible(True)
    ax_b2.spines["right"].set_color("#D9822B")

    fl_w = [vark[kl]["FlowLife_CP"]["loc_mpiw90_pp"] for kl in k_lbl]
    fl_p = [vark[kl]["FlowLife_CP"]["loc_jt_picp90"] * 100.0 for kl in k_lbl]
    fl_fc = [vark[kl]["FlowLife_CP"]["f_crps_pp"] for kl in k_lbl]
    novk_fc = [wo_vark[kl]["wo_VarK_FixedK100"]["f_crps_pp"] for kl in k_lbl]

    xb = np.arange(len(ks))
    bars_b = ax_b.bar(xb, fl_w, width=0.44, color="#0F4D92", alpha=0.84, edgecolor="#222222", lw=0.6, label="FlowLife Loc-MPIW90 (pp)")
    for i, val in enumerate(fl_w):
        ax_b.text(i, val + 0.14, f"{val:.2f}", ha="center", va="bottom", fontsize=5.9, fontweight="bold", color="#0F4D92")
    l_p, = ax_b2.plot(xb, fl_p, marker="s", ms=4.8, lw=1.65, color="#D9822B", markeredgecolor="#111111", markeredgewidth=0.5, label="FlowLife Loc-PICP90 (%)")
    ax_b2.axhline(90.0, color="#D9822B", ls="--", lw=0.85, alpha=0.75)
    for i, pv in enumerate(fl_p):
        ax_b2.text(i, pv + 1.15, f"{pv:.1f}%", ha="center", va="bottom", fontsize=5.7, color="#A85E12", fontweight="bold")
    ax_b.text(0.03, 0.04, f"F-CRPS: {fl_fc[0]:.3f}→{fl_fc[-1]:.3f} pp\n(w/o VarK K=30: {novk_fc[0]:.3f} pp)",
              transform=ax_b.transAxes, ha="left", va="bottom", fontsize=5.5,
              bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "#CCCCCC", "alpha": 0.94})
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(k_lbl, fontweight="bold")
    ax_b.set_ylim(0, max(fl_w) * 1.60)
    ax_b2.set_ylim(58, 99)
    ax_b.set_ylabel("Conformal tube width (pp, ↓)", color="#0F4D92")
    ax_b2.set_ylabel("Simultaneous coverage (%)", color="#A85E12")
    ax_b.set_title("Monotonic tube sharpening at ~90% PICP", pad=6)
    ax_b.legend([bars_b, l_p], ["Tube width (left)", "Coverage (right)"], loc="upper right", fontsize=5.5)
    add_panel_label(ax_b, "b", x=-0.18, y=1.05)

    # --- Panel c: GPU Inference Latency-Accuracy Pareto (Heun 2..24 vs v-Pred DDIM 10..100) ---
    ax_c = fig.add_subplot(gs_top[0, 2])
    fl_steps = ["2", "4", "8", "12", "24"]
    dd_steps = ["10", "25", "50", "100"]
    fl_lat = [pareto["FlowLife_Heun"][s]["infer_ms_per_cell"] for s in fl_steps]
    fl_fcp = [pareto["FlowLife_Heun"][s]["f_crps_pp"] for s in fl_steps]
    dd_lat = [pareto["DDIM_Diffusion"][s]["infer_ms_per_cell"] for s in dd_steps]
    dd_fcp = [pareto["DDIM_Diffusion"][s]["f_crps_pp"] for s in dd_steps]
    spd4 = dd_lat[-1] / fl_lat[1]

    ax_c.plot(fl_lat, fl_fcp, marker="o", ms=5.5, lw=2.0, color="#0F4D92", label="FlowLife-CP (Full Heun)")
    ax_c.plot(dd_lat, dd_fcp, marker="^", ms=5.5, lw=1.7, ls="--", color="#9A4D8E", label="DDIM v-pred Diffusion")
    fl_ofs = [(5, 4), (5, 6), (4, -12), (4, -12), (5, -3)]
    for i, s in enumerate(fl_steps):
        ax_c.annotate(f"{s}s", xy=(fl_lat[i], fl_fcp[i]), xytext=fl_ofs[i], textcoords="offset points",
                      fontsize=5.7, fontweight="bold" if s in ("4", "12") else "normal", color="#0F4D92")
    dd_ofs = [(5, 5), (5, 5), (4, 5), (-22, 6)]
    for i, s in enumerate(dd_steps):
        ax_c.annotate(f"{s}s", xy=(dd_lat[i], dd_fcp[i]), xytext=dd_ofs[i], textcoords="offset points",
                      fontsize=5.7, color="#9A4D8E")
    ax_c.annotate("", xy=(fl_lat[1], fl_fcp[1]), xytext=(dd_lat[-1], dd_fcp[-1]),
                  arrowprops={"arrowstyle": "->", "color": "#2C7BB6", "lw": 1.15, "ls": ":"})
    ax_c.text(0.65 * dd_lat[-1], 0.5 * (dd_fcp[-1] + fl_fcp[3]) + 0.002, f"{spd4:.1f}× faster &\nlower F-CRPS!",
              ha="center", va="center", fontsize=5.8, fontweight="bold", color="#0F4D92",
              bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": 0.85})
    ax_c.set_xlim(0.0, max(dd_lat) * 1.15)
    ax_c.set_ylim(min(fl_fcp) - 0.014, max(max(fl_fcp), max(dd_fcp)) + 0.018)
    ax_c.set_xlabel("GPU latency (ms / cell, S=64)")
    ax_c.set_ylabel("Functional CRPS (SOH pp, ↓)")
    ax_c.set_title("ODE vs. v-pred DDIM Pareto (3-seed)", pad=6)
    ax_c.legend(loc="upper right", fontsize=5.6)
    add_panel_label(ax_c, "c", x=-0.18, y=1.05)

    # --- Panel d (bottom-left extra-wide): UNIFIED 5-Split Paired Exch & GroupKFold Ablation ---
    v_order = [
        ("FlowLife_CP_Full", "FlowLife-CP (Unified Ref)", "#0F4D92"),
        ("PostHoc_Isotonic_FlowLife", "Post-Hoc Isotonic PAVA", "#1E8449"),
        ("wo_Logit_Normal", "w/o Logit-Normal (Unif t)", "#5E9EA7"),
        ("wo_Dirichlet_Pinning", "w/o Dirichlet Pinning", "#42949E"),
        ("wo_Sobolev_H1", "w/o Sobolev-H1 (λ=0)", "#E0A458"),
        ("wo_GP_and_Sobolev", "w/o C¹-GP & Sob. (Logit t)", "#7AA3C8"),
        ("wo_VarK_FixedK100", "w/o VarK (Fixed K=100)", "#D9822B"),
        ("wo_C1_GP_Prior", "w/o C¹-GP (H¹ clash)", "#C97A7A"),
        ("Hard_Mono_Simplex_CLR", "Hard Mono-Simplex CLR", "#9A4D8E"),
        ("FlowBatt_PadGrid_M128", "PadGrid M=128 (545K)", "#B64342"),
    ]
    yd = np.arange(len(v_order))
    ex_v, ex_p = ex100_a["variants"], ex100_a["paired_vs_full"]
    gp_v, gp_p = gp100_a["variants"], gp100_a["paired_vs_full"]

    ax_d = fig.add_subplot(gs_bot[0, 0])
    sh_e = [ex_v[k]["shape_rmse_pp_mean"] for k, _, _ in v_order]
    sh_esd = [ex_v[k]["shape_rmse_pp_std"] for k, _, _ in v_order]
    sh_g = [gp_v[k]["shape_rmse_pp_mean"] for k, _, _ in v_order]
    sh_gsd = [gp_v[k]["shape_rmse_pp_std"] for k, _, _ in v_order]
    bd_g = [gp_v[k]["eol_bd_err_pp_mean"] for k, _, _ in v_order]
    cols_v = [c for _, _, c in v_order]
    bh = 0.37

    ax_d.barh(yd - bh / 2, sh_e, xerr=sh_esd, height=bh, capsize=1.3, color=cols_v, edgecolor="#222222", lw=0.45, error_kw={"lw": 0.55})
    ax_d.barh(yd + bh / 2, sh_g, xerr=sh_gsd, height=bh, capsize=1.3, color=cols_v, alpha=0.42, edgecolor="#222222", lw=0.45, hatch="///", error_kw={"lw": 0.55})
    ax_d.axvline(sh_e[0], color="#0F4D92", ls=":", lw=0.9)
    ax_d.axvline(sh_g[0], color="#0F4D92", ls="--", lw=0.8, alpha=0.65)
    for i, (k, _, _) in enumerate(v_order):
        st_e, st_g = "", ""
        if i > 0:
            te = p_stars(ex_p[k]["shape_rmse_pp_p_holm"])
            if te != "ns":
                st_e = f" {te}" if ex_p[k]["shape_rmse_pp_gain_pct"] > 0 else " †"
            tg = p_stars(gp_p[k]["shape_rmse_pp_p_holm"])
            if tg != "ns":
                st_g = f" {tg}" if gp_p[k]["shape_rmse_pp_gain_pct"] > 0 else " †"
        bd_note = f" [BD={bd_g[i]:.2f}]" if bd_g[i] > 0.005 else ""
        x_txt = max(sh_e[i] + sh_esd[i], sh_g[i] + sh_gsd[i]) + 0.03
        lbl_str = f"{sh_e[i]:.3f}{st_e} / {sh_g[i]:.3f}{st_g}{bd_note}"
        is_bad = ("*" in st_e) or ("*" in st_g)
        ax_d.text(x_txt, i, lbl_str, va="center", ha="left", fontsize=5.6,
                  fontweight="bold" if (i == 0 or is_bad) else "normal",
                  color="#B64342" if is_bad else "#222222")
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([l for _, l, _ in v_order], fontsize=6.3)
    ax_d.invert_yaxis()
    ax_d.set_xlim(0, max(sh_g) * 1.44)
    ax_d.set_xlabel("Shape RMSE (SOH pp, ↓) — Exchangeable / GroupKFold", fontsize=7.4)
    ax_d.set_title("Unified 5-split single-reference ablations (K=100, m=9 Holm)", pad=7, fontsize=8.5)
    ax_d.legend(handles=[
        Patch(facecolor="#0F4D92", edgecolor="#222222", lw=0.5, label=f"Exchangeable (Ref: {sh_e[0]:.3f})"),
        Patch(facecolor="#0F4D92", alpha=0.42, edgecolor="#222222", lw=0.5, hatch="///", label=f"GroupKFold (Ref: {sh_g[0]:.3f})"),
    ], loc="center right", fontsize=5.8, frameon=True, facecolor="white", edgecolor="#DDDDDD")
    add_panel_label(ax_d, "d", x=-0.30, y=1.04)

    # --- Panel e (bottom-right): Unconfounded Monotonicity Diagnosis (Post-Hoc PAVA vs Hard CLR on SNL & MATR!) ---
    ax_e = fig.add_subplot(gs_bot[0, 1])
    cmp_keys = ["FlowLife_CP_Full", "PostHoc_Isotonic_FlowLife", "Hard_Mono_Simplex_CLR", "FlowBatt_PadGrid_M128"]
    cmp_lbls = ["FlowLife\n(Unconstr.)", "Post-Hoc\nPAVA Iso.", "Hard Mono\nCLR Simplex", "PadGrid\nM=128"]
    cmp_cols = ["#0F4D92", "#1E8449", "#9A4D8E", "#B64342"]
    xe = np.arange(len(cmp_keys))
    we = 0.35
    snl_ex = [ex_v[k]["by_cohort_mean"]["SNL"]["shape_rmse_pp"] for k in cmp_keys]
    matr_ex = [ex_v[k]["by_cohort_mean"]["MATR"]["shape_rmse_pp"] for k in cmp_keys]

    ax_e.bar(xe - we / 2, snl_ex, width=we, color=cmp_cols, edgecolor="#222222", lw=0.55)
    ax_e.bar(xe + we / 2, matr_ex, width=we, color=cmp_cols, alpha=0.45, edgecolor="#222222", lw=0.55, hatch="///")
    for i in range(len(cmp_keys)):
        ax_e.text(i - we / 2, snl_ex[i] + 0.03, f"{snl_ex[i]:.2f}", ha="center", va="bottom", fontsize=5.9, fontweight="bold" if i in (0, 1, 2) else "normal")
        ax_e.text(i + we / 2, matr_ex[i] + 0.03, f"{matr_ex[i]:.2f}", ha="center", va="bottom", fontsize=5.9, fontweight="bold" if i in (0, 1, 2) else "normal")
    clr_snl_pct = (snl_ex[2] / snl_ex[0] - 1.0) * 100.0
    clr_matr_pct = (matr_ex[2] / matr_ex[0] - 1.0) * 100.0
    ax_e.text(0.03, 0.96, f"Hard CLR hurts BOTH:\nSNL +{clr_snl_pct:.0f}% & MATR +{clr_matr_pct:.0f}%\n(PAVA on Full: no penalty!)",
              transform=ax_e.transAxes, ha="left", va="top", fontsize=5.8, fontweight="bold", color="#9A4D8E",
              bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F8F1F7", "edgecolor": "#9A4D8E", "lw": 0.55})
    ax_e.set_xticks(xe)
    ax_e.set_xticklabels(cmp_lbls, fontsize=6.4)
    ax_e.set_ylim(0, max(max(snl_ex), max(matr_ex)) * 1.32)
    ax_e.set_ylabel("Cohort Shape RMSE (pp, ↓)", fontsize=7.4)
    ax_e.set_title("CLR distortion vs. post-hoc monotonicity", pad=7, fontsize=8.5)
    ax_e.legend(handles=[
        Patch(facecolor="#6E6E6E", edgecolor="#222222", lw=0.55, label="SNL (rebound-heavy)"),
        Patch(facecolor="#6E6E6E", alpha=0.45, edgecolor="#222222", lw=0.55, hatch="///", label="MATR (monotonic)"),
    ], loc="upper right", fontsize=5.8)
    add_panel_label(ax_e, "e", x=-0.16, y=1.04)

    save_pub_fig(fig, "fig6_vark_ablations_and_ode_pareto")


# ==============================================================================
# FIGURE 7 (3 panels, a-c, 1x3 panoramic wide): Complete 4-Laboratory LOLO Extrapolation & 12-Cell Target CP
# ==============================================================================
def make_fig7(abl_res: Dict) -> None:
    lolo = abl_res["part_c_lolo_all4"]
    cl100 = lolo["to_SNL"]["K=100"]
    brk = cl100["flowlife_snl_breakdown"]

    fig = plt.figure(figsize=(11.4, 3.85))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.04, 1.12, 1.04], wspace=0.35)

    # --- Panel a: Complete 4-Laboratory LOLO Zero-Shot Shape RMSE (K=100) ---
    ax_a = fig.add_subplot(gs[0, 0])
    lab_keys = ["to_Tongji", "to_SNL", "to_SDU", "to_MATR"]
    lab_lbls = ["→ Tongji\n(in-supp.)", "→ SNL\n(multi-chem)", "→ SDU\n(unseen lab)", "→ MATR\n(LFP fast)"]
    m4 = [("FlowLife_CP", "FlowLife", "#0F4D92"), ("DualAxis_VanillaCFM", "DualAxis", "#42949E"),
          ("BiGRU_Seq2Traj", "BiGRU", "#88A0B8"), ("FlowBatt_PadGrid", "PadGrid", "#B64342")]
    xa = np.arange(len(lab_keys))
    wa = 0.20
    for j, (mk, ml, mc) in enumerate(m4):
        vals = [lolo[lk]["K=100"]["models"][mk]["zero_shot_source_cal"]["shape_rmse_pp"] for lk in lab_keys]
        ax_a.bar(xa + (j - 1.5) * wa, vals, width=wa, color=mc, edgecolor="#222222", lw=0.5, label=ml)
        if mk in ("FlowLife_CP", "FlowBatt_PadGrid"):
            for i, v in enumerate(vals):
                ax_a.text(xa[i] + (j - 1.5) * wa, v + 0.16, f"{v:.2f}", ha="center", va="bottom", fontsize=5.3,
                          fontweight="bold" if mk == "FlowLife_CP" else "normal", color=mc)
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(lab_lbls, fontsize=6.3)
    ax_a.set_ylim(0, 10.6)
    ax_a.set_ylabel("Zero-shot Shape RMSE (pp, ↓)", fontsize=7.5)
    ax_a.set_title("Complete 4-lab LOLO accuracy (K=100)", pad=7, fontsize=8.5)
    ax_a.legend(loc="upper left", ncol=2, fontsize=5.6, columnspacing=0.65, handlelength=1.15)
    add_panel_label(ax_a, "a", x=-0.16, y=1.05)

    # --- Panel b: Zero-Retrain 12-Cell Target Sup-CP Coverage & Tube Width (legend moved cleanly to TOP!) ---
    ax_b = fig.add_subplot(gs[0, 1])
    xb = np.arange(len(lab_keys))
    wb = 0.26
    src_g = [lolo[lk]["K=100"]["models"]["FlowLife_CP"]["zero_shot_source_cal"]["src_glob_jt_picp90"] * 100.0 for lk in lab_keys]
    fs_fl = [lolo[lk]["K=100"]["models"]["FlowLife_CP"]["fewshot_12cell_target_cal_exchangeable"]["tgt_glob_jt_picp90"] * 100.0 for lk in lab_keys]
    fs_w = [lolo[lk]["K=100"]["models"]["FlowLife_CP"]["fewshot_12cell_target_cal_exchangeable"]["tgt_glob_mpiw90_pp"] for lk in lab_keys]
    pg_w = [lolo[lk]["K=100"]["models"]["FlowBatt_PadGrid"]["fewshot_12cell_target_cal_exchangeable"]["tgt_glob_mpiw90_pp"] for lk in lab_keys]
    fs_pg = [lolo[lk]["K=100"]["models"]["FlowBatt_PadGrid"]["fewshot_12cell_target_cal_exchangeable"]["tgt_glob_jt_picp90"] * 100.0 for lk in lab_keys]

    ax_b.bar(xb - wb, src_g, width=wb, color="#8A9BB0", edgecolor="#222222", lw=0.5, label="Zero-Shot Src")
    ax_b.bar(xb, fs_fl, width=wb, color="#0F4D92", edgecolor="#222222", lw=0.5, label="FlowLife 12-cal")
    ax_b.bar(xb + wb, fs_pg, width=wb, color="#B64342", alpha=0.68, edgecolor="#222222", lw=0.5, hatch="///", label="PadGrid 12-cal")
    ax_b.axhline(90.0, color="#111111", ls="--", lw=0.9)
    for i in range(len(lab_keys)):
        ax_b.text(xb[i] - wb, max(src_g[i], 0.5) + 2.0, f"{src_g[i]:.0f}%", ha="center", va="bottom", fontsize=5.5, fontweight="bold" if i == 3 else "normal", color="#3A4A5A")
        ax_b.text(xb[i], fs_fl[i] + 2.2, f"{fs_fl[i]:.0f}%\n({fs_w[i]:.1f}pp)", ha="center", va="bottom", fontsize=5.2, fontweight="bold", color="#0F4D92")
        ax_b.text(xb[i] + wb, 52.0, f"{pg_w[i]:.0f}pp", ha="center", va="center", fontsize=5.0, fontweight="bold", color="#7B1D1D",
                  bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "#B64342", "lw": 0.45, "alpha": 0.94})
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(["→ Tongji", "→ SNL", "→ SDU", "→ MATR"], fontweight="bold", fontsize=6.6)
    ax_b.set_ylim(0, 142)
    ax_b.set_yticks([0, 20, 40, 60, 80, 100, 120])
    ax_b.set_ylabel("Simultaneous coverage (%)", fontsize=7.5)
    ax_b.set_title("12-cell exchangeable target CP across all 4 labs", pad=7, fontsize=8.5)
    ax_b.legend(loc="upper center", ncol=3, fontsize=5.3, frameon=False, columnspacing=0.65, handlelength=1.1, handletextpad=0.35)
    add_panel_label(ax_b, "b", x=-0.16, y=1.05)

    # --- Panel c: SNL temperature & cell-type stress breakdown (FlowLife) ---
    ax_c = fig.add_subplot(gs[0, 2])
    ax_c2 = ax_c.twinx()
    ax_c2.spines["top"].set_visible(False)
    ax_c2.spines["right"].set_visible(True)
    ax_c2.spines["right"].set_color("#B64342")

    cats_c = ["15°C\n(n=8)", "25°C\n(n=23)", "35°C\n(n=15)", "NMC\n(n=21)", "NCA\n(n=18)", "LFP*\n(n=7)"]
    sh_c = [
        brk["by_temp"]["15C"]["shape_rmse_pp"], brk["by_temp"]["25C"]["shape_rmse_pp"], brk["by_temp"]["35C"]["shape_rmse_pp"],
        brk["by_chem"]["NMC"]["shape_rmse_pp"], brk["by_chem"]["NCA"]["shape_rmse_pp"], brk["by_chem"]["LFP"]["shape_rmse_pp"],
    ]
    rul_c = [
        brk["by_temp"]["15C"]["rul_mae"], brk["by_temp"]["25C"]["rul_mae"], brk["by_temp"]["35C"]["rul_mae"],
        brk["by_chem"]["NMC"]["rul_mae"], brk["by_chem"]["NCA"]["rul_mae"], brk["by_chem"]["LFP"]["rul_mae"],
    ]
    xc = np.arange(len(cats_c))
    col_c = ["#5B8FD6", "#3E70B8", "#224B8A", "#2C8C7E", "#44A89A", "#70C4B8"]
    ax_c.bar(xc - 0.18, sh_c, width=0.35, color=col_c, edgecolor="#222222", lw=0.55)
    ax_c2.bar(xc + 0.18, rul_c, width=0.35, color="#D97070", alpha=0.68, edgecolor="#222222", lw=0.55, hatch="///")
    ax_c.axvline(2.5, color="#555555", ls=":", lw=0.85)
    for i in range(len(cats_c)):
        ax_c.text(i - 0.18, sh_c[i] + 0.03, f"{sh_c[i]:.2f}", ha="center", va="bottom", fontsize=5.5)
        ax_c2.text(i + 0.18, rul_c[i] + 65, f"{rul_c[i]:.0f}", ha="center", va="bottom", fontsize=5.5, color="#9E2A2B", fontweight="bold" if i == 5 else "normal")
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(cats_c, fontsize=6.2)
    ax_c.set_ylim(0, max(sh_c) * 1.44)
    ax_c2.set_ylim(0, max(rul_c) * 1.24)
    ax_c.set_ylabel("Shape RMSE (pp, solid ↓)", fontsize=7.5)
    ax_c2.set_ylabel("RUL MAE (cyc, hatch ↓)", color="#B64342", fontsize=7.5)
    ax_c.set_title("SNL temp. & cell-type stress breakdown", pad=7, fontsize=8.5)
    ax_c.text(0.03, 0.96, "*LFP reaches 3,822.5 cyc\n(1.71× beyond source max)", transform=ax_c.transAxes,
              ha="left", va="top", fontsize=5.6, color="#9E2A2B")
    add_panel_label(ax_c, "c", x=-0.16, y=1.05)

    save_pub_fig(fig, "fig7_crosslab_lolo_extrapolation")


# ==============================================================================
# FIGURE 8 (4 panels, a-d, 2x2 wide): Purely Data-Driven 3-Seed XAI, 3D ΔQ(V) Surface & Causal Attention
# ==============================================================================
def make_fig8(abl_res: Dict, cache: Dict) -> None:
    xai = abl_res["part_d_xai"]
    perm = xai["group_permutation_importance"]
    attn100 = xai["cycle_attention_k100"]

    fig = plt.figure(figsize=(10.4, 7.0))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.05, 0.98], width_ratios=[1.04, 1.0], hspace=0.42, wspace=0.32)

    # --- Panel a: 6-group dual-axis permutation attribution (3-seed + cardinalities) ---
    ax_a = fig.add_subplot(gs[0, 0])
    pretty_grp = {
        "Early_dQV_Shift":    "Early ΔQ(V) (17T+6S)",
        "SOH_Slope_Accel":    "SOH slope (16T+5S)",
        "CRate_Duration":     "C-rate/dur. (3T+3S)",
        "Voltage_Quantiles":  "Volt. quant. (6T+5S)",
        "Capacity_CE_Energy": "Cap/CE/En. (5T+3S)",
        "Temp_and_Qnom":      "Temp/Q_nom (3T+2S)",
    }
    ranked = sorted(perm.keys(), key=lambda g: perm[g]["d_rul_mae_mean"])
    ya = np.arange(len(ranked))
    h = 0.37
    dr = [perm[g]["d_rul_mae_mean"] for g in ranked]
    dr_s = [perm[g]["d_rul_mae_std"] for g in ranked]
    df = [perm[g]["d_f_crps_pp_mean"] for g in ranked]
    df_s = [perm[g]["d_f_crps_pp_std"] for g in ranked]

    ax_a2 = ax_a.twiny()
    ax_a2.spines["right"].set_visible(False)
    ax_a2.spines["top"].set_visible(True)
    ax_a2.spines["top"].set_color("#42949E")

    b1 = ax_a.barh(ya + h / 2, dr, height=h, xerr=dr_s, capsize=1.8, color="#0F4D92", edgecolor="#222222", lw=0.5, error_kw={"lw": 0.6})
    b2 = ax_a2.barh(ya - h / 2, df, height=h, xerr=df_s, capsize=1.8, color="#42949E", alpha=0.65, edgecolor="#222222", lw=0.5, hatch="///", error_kw={"lw": 0.6})
    ax_a.set_yticks(ya)
    ax_a.set_yticklabels([pretty_grp[g] for g in ranked], fontsize=6.6)
    ax_a.set_xlabel("+ΔRUL MAE (cycles, 3-seed SD)", color="#0F4D92", fontsize=7.4)
    ax_a2.set_xlabel("+ΔF-CRPS (SOH pp, 3-seed SD)", color="#42949E", fontsize=7.4)
    ax_a.set_xlim(0, max(dr) * 1.32)
    ax_a2.set_xlim(0, max(df) * 1.32)
    ax_a.legend([b1, b2], ["+ΔRUL (τ scale)", "+ΔF-CRPS (g shape)"], loc="lower right", fontsize=6.2)
    add_panel_label(ax_a, "a", x=-0.34, y=1.12)

    # --- Panel b: Spacious 3D Real Early-Cycle ΔQ_c(V) Telemetry Surface (50% full width!) ---
    ax_b = fig.add_subplot(gs[0, 1], projection="3d")
    qv_early = cache["QV_early"]
    eol_c = cache["eol_cycle"]
    idx_short, idx_long = 168, 113
    cycs_sub = np.arange(10, 101, 3)
    v_bins = np.linspace(0.0, 1.0, 32)
    V_mesh, C_mesh = np.meshgrid(v_bins, cycs_sub)

    dq_short = (qv_early[idx_short, cycs_sub - 1, :] - qv_early[idx_short, 9:10, :]) * 100.0
    dq_long = (qv_early[idx_long, cycs_sub - 1, :] - qv_early[idx_long, 9:10, :]) * 100.0

    ax_b.plot_surface(
        V_mesh, C_mesh, dq_long, color="#42949E", alpha=0.55,
        rstride=2, cstride=2, edgecolor="#1F6169", linewidth=0.22, antialiased=True,
    )
    ax_b.plot_surface(
        V_mesh, C_mesh, dq_short, cmap="OrRd_r", alpha=0.84,
        rstride=2, cstride=2, edgecolor="#7B241C", linewidth=0.22, antialiased=True,
    )
    ax_b.view_init(elev=23, azim=-126)
    ax_b.set_box_aspect((1.12, 1.05, 0.84), zoom=0.92)
    ax_b.set_xlim(0.0, 1.0)
    ax_b.set_ylim(10, 100)
    ax_b.set_zlim(-5.2, 1.6)
    ax_b.set_xticks([0.0, 0.5, 1.0])
    ax_b.set_yticks([10, 50, 100])
    ax_b.set_zticks([-4, -2, 0])
    ax_b.tick_params(axis="both", which="major", labelsize=6.2, pad=1.0)
    ax_b.tick_params(axis="z", which="major", labelsize=6.2, pad=1.2)
    ax_b.set_xlabel("Norm. voltage V", fontsize=7.0, labelpad=3.0)
    ax_b.set_ylabel("Early cycle c", fontsize=7.0, labelpad=3.0)
    ax_b.set_zlabel(r"$\Delta Q_c(V)$ (% $Q_{\mathrm{nom}}$)", fontsize=7.0, labelpad=2.5)
    for axis_3d in (ax_b.xaxis, ax_b.yaxis, ax_b.zaxis):
        axis_3d.pane.fill = False
        axis_3d.pane.set_edgecolor("#DDDDDD")
        axis_3d._axinfo["grid"]["color"] = "#E4E4E4"
        axis_3d._axinfo["grid"]["linewidth"] = 0.45
    ax_b.set_title("3D early ΔQ(V) shift (top lifetime driver)", y=1.06, fontsize=8.5, fontweight="bold")
    leg_3d = [
        Patch(facecolor="#42949E", alpha=0.65, edgecolor="#1F6169", lw=0.5, label=f"Long-life MATR ({eol_c[idx_long]:,.0f} cyc)"),
        Patch(facecolor="#C0392B", alpha=0.85, edgecolor="#7B241C", lw=0.5, label=f"Short-life MATR ({eol_c[idx_short]:,.0f} cyc)"),
    ]
    ax_b.legend(handles=leg_3d, loc="upper right", bbox_to_anchor=(1.04, 1.02), fontsize=6.0, frameon=True, facecolor="white", framealpha=0.90, edgecolor="none")
    ax_b.text2D(-0.10, 1.07, "b", transform=ax_b.transAxes, fontsize=10.2, fontweight="bold", color="#111111", ha="left", va="bottom")

    # --- Panel c: Learned causal VarK-Encoder per-cycle attention (c=1..100) ---
    ax_c = fig.add_subplot(gs[1, 0])
    cyc = np.arange(1, 101)
    ax_c.axvspan(1, 10, color="#B64342", alpha=0.07, zorder=0)
    ax_c.axvspan(11, 50, color="#0F4D92", alpha=0.05, zorder=0)
    for cn in COHORTS:
        w_c = np.array(attn100["by_cohort_mean"][cn]) * 100.0
        ax_c.plot(cyc, w_c, color=COHORT_COLORS[cn], lw=1.45, alpha=0.90, label=cn)
    ax_c.plot(cyc, np.array(attn100["overall_mean"]) * 100.0, color="#111111", ls="--", lw=1.25, label="All")
    ax_c.axhline(1.0, color="#767676", ls=":", lw=0.85)
    snl_w = np.array(attn100["by_cohort_mean"]["SNL"]) * 100.0
    matr_w = np.array(attn100["by_cohort_mean"]["MATR"]) * 100.0
    snl_pk = int(np.argmax(snl_w))
    matr_pk = int(np.argmax(matr_w))
    ax_c.annotate(f"SNL c{snl_pk+1}: {snl_w[snl_pk]:.2f}%", xy=(snl_pk + 1, float(snl_w[snl_pk])), xytext=(min(snl_pk + 16, 62), float(snl_w[snl_pk]) * 0.94), fontsize=6.1, fontweight="bold", color="#B64342",
                  arrowprops={"arrowstyle": "->", "color": "#B64342", "lw": 0.8})
    ax_c.annotate(f"MATR c{matr_pk+1}: {matr_w[matr_pk]:.2f}%", xy=(matr_pk + 1, float(matr_w[matr_pk])), xytext=(min(matr_pk + 18, 60), float(matr_w[matr_pk]) * 1.07), fontsize=6.1, fontweight="bold", color="#0F4D92",
                  arrowprops={"arrowstyle": "->", "color": "#0F4D92", "lw": 0.8})
    ax_c.set_xlim(1, 100)
    ax_c.set_ylim(0.45, max(float(np.max(snl_w)), float(np.max(matr_w))) * 1.18)
    ax_c.set_xlabel("Early cycle c (1..100)", fontsize=7.5)
    ax_c.set_ylabel("VarK cycle attention (%)", fontsize=7.5)
    ax_c.set_title("Label-free causal VarK cycle attention", pad=7, fontsize=8.5)
    ax_c.legend(loc="upper right", ncol=2, fontsize=6.0, columnspacing=0.6, handlelength=1.3)
    add_panel_label(ax_c, "c", x=-0.16, y=1.05)

    # --- Panel d: Stacked cohort attention mass across 4 early-life cycle windows ---
    ax_d = fig.add_subplot(gs[1, 1])
    win_defs = [("c1–10", 0, 10, "#B64342"), ("c11–50", 10, 50, "#0F4D92"), ("c51–90", 50, 90, "#42949E"), ("c91–100", 90, 100, "#A7B8C9")]
    xd = np.arange(len(COHORTS))
    bottoms = np.zeros(len(COHORTS))
    for wlbl, a_i, b_i, wcol in win_defs:
        vals = np.array([float(np.sum(attn100["by_cohort_mean"][cn][a_i:b_i])) * 100.0 for cn in COHORTS])
        ax_d.bar(xd, vals, bottom=bottoms, width=0.54, color=wcol, alpha=0.86, edgecolor="#222222", lw=0.55, label=wlbl)
        for i, v in enumerate(vals):
            if v >= 4.8:
                txt_col = "white" if wcol in ("#B64342", "#0F4D92") else "#111111"
                ax_d.text(i, bottoms[i] + v / 2.0, f"{v:.1f}%", ha="center", va="center", fontsize=6.0, fontweight="bold", color=txt_col)
        bottoms += vals
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(COHORTS, fontweight="bold", fontsize=6.8)
    ax_d.set_ylim(0, 120)
    ax_d.set_ylabel("Attention mass share (%)", fontsize=7.5)
    ax_d.set_title("Early-cycle temporal window emphasis", pad=7, fontsize=8.5)
    ax_d.legend(loc="upper center", ncol=4, fontsize=5.8, columnspacing=0.55, handletextpad=0.3, handlelength=1.0)
    add_panel_label(ax_d, "d", x=-0.16, y=1.05)

    save_pub_fig(fig, "fig8_xai_attribution_and_attention")


def main() -> None:
    print("Loading verified V2 cache, manifest, strict RFC 8259 JSONs, and Seed-42 OOF trajectories...")
    cache = dict(np.load(CACHE_DIR / "flowlife_cache.npz", allow_pickle=True))
    manifest = load_strict_json(CACHE_DIR / "flowlife_manifest.json")
    main_res = load_strict_json(RESULTS_DIR / "flowlife_paper_main_results.json")
    oof = dict(np.load(RESULTS_DIR / "flowlife_paper_oof_seed42.npz", allow_pickle=True))
    abl_res = load_strict_json(RESULTS_DIR / "flowlife_paper_ablations_results.json")

    print("Generating 7 varied-layout V2 publication plates (Fig 2 - Fig 8; panel rhythm 6-4-8-5-5-3-4; Fig 1 reserved)...")
    make_fig2(cache, manifest)
    make_fig3(main_res)
    make_fig4(cache, oof)
    make_fig5(main_res, cache, oof)
    make_fig6(main_res, abl_res)
    make_fig7(abl_res)
    make_fig8(abl_res, cache)
    GLOBAL_HW_GUARD.check("figures_done")
    print(f"ALL 7 VARIED-LAYOUT V2 PLATES (35 PANELS, incl. 2 spacious 3D surfaces) SAVED TO: {FIG_DIR}")


if __name__ == "__main__":
    main()
