#!/usr/bin/env python3
"""Generate 100% V2 data-driven Graphical Abstract for Journal of Energy Storage (FlowLife-CP V2)."""
from pathlib import Path
import json
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from flowlife_config import CACHE_DIR, FIGURES_DIR as OUT_DIR, RESULTS_DIR as RES_DIR  # noqa: E402

OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8.0,
    "axes.titlesize": 9.2,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

main_j = json.loads((RES_DIR / "flowlife_paper_main_results.json").read_text(encoding="utf-8"))
abl_j = json.loads((RES_DIR / "flowlife_paper_ablations_results.json").read_text(encoding="utf-8"))
cache = np.load(CACHE_DIR / "flowlife_cache.npz", allow_pickle=True)
oof = np.load(RES_DIR / "flowlife_paper_oof_seed42.npz", allow_pickle=True)

ex100 = main_j["results_exchangeable_5fold_5seed"]["K=100"]["models"]
ex100_p = main_j["results_exchangeable_5fold_5seed"]["K=100"]["paired_vs_flowlife"]
gk100 = main_j["results_protocol_disjoint_groupkfold_5seed"]["K=100"]["models"]
ode_fl = abl_j["part_b_ode_pareto"]["FlowLife_Heun"]
ode_dd = abl_j["part_b_ode_pareto"]["DDIM_Diffusion"]
snl_fl = abl_j["part_c_lolo_all4"]["to_SNL"]["K=100"]["models"]["FlowLife_CP"]
tj_fl = abl_j["part_c_lolo_all4"]["to_Tongji"]["K=100"]["models"]["FlowLife_CP"]

fig = plt.figure(figsize=(11.5, 4.6), facecolor="white")
fig.suptitle(
    "FlowLife-CP: Dual-Axis Functional Flow Matching with Exact Localized Conformal Tubes (4 Labs, 370 Cells)",
    fontsize=10.6, fontweight="bold", color="#0F2A4A", y=0.965,
)

gs = fig.add_gridspec(1, 3, left=0.055, right=0.985, top=0.835, bottom=0.205, wspace=0.28)

# --- Panel 1: Exact Normalized-Life s-Space Conformal Tube (100% honest coordinate alignment!) ---
ax1 = fig.add_subplot(gs[0, 0])
cidx = oof["FlowLife_CP_K100__cell_idx"]
coh = cache["cohort_id"][cidx]
fl_pred = oof["FlowLife_CP_K100__soh_pred"]
fl_true = oof["FlowLife_CP_K100__soh_true"]
fl_hw = oof["FlowLife_CP_K100__loc_hw"]
fl_rul = oof["FlowLife_CP_K100__rul_pred"]
pg_pred = oof["FlowBatt_PadGrid_CP_K100__soh_pred"]

pos_m = np.where(coh == 0)[0]
errs_m = np.sqrt(np.mean((fl_pred[pos_m, :31] - fl_true[pos_m, :31]) ** 2, axis=1)) * 100.0
rul_true_m = np.maximum(cache["eol_cycle"][cidx[pos_m]] - 99.0, 1.0)
r_sh_m = np.argsort(np.argsort(errs_m))
r_ru_m = np.argsort(np.argsort(np.abs(fl_rul[pos_m] - rul_true_m)))
p_i = int(pos_m[np.argsort(r_sh_m + r_ru_m)[len(pos_m) // 2]])
gid = int(cidx[p_i])
soh_k = float(cache["SOH_full"][gid][99])
eo = float(cache["eol_cycle"][gid])
s_full = np.linspace(0.0, 1.0, 33)

y_true_s = np.concatenate([[soh_k], fl_true[p_i]]) * 100.0
y_fl_s = np.concatenate([[soh_k], fl_pred[p_i]]) * 100.0
hw_fl_s = np.concatenate([[0.0], fl_hw[p_i], [0.0]]) * 100.0
y_pg_s = np.concatenate([[soh_k], pg_pred[p_i]]) * 100.0

ax1.axhline(80.0, color="#999999", ls="--", lw=0.8)
ax1.fill_between(s_full, y_fl_s - hw_fl_s, y_fl_s + hw_fl_s, color="#1B6CA8", alpha=0.25, label="Exact Guan-LCP 90% tube (s-space)")
ax1.plot(s_full, y_true_s, color="#111111", lw=1.7, label="Ground-truth shape SOH(s)")
ax1.plot(s_full, y_fl_s, color="#0F4D92", lw=1.8, label="FlowLife-CP median")
ax1.plot(s_full, y_pg_s, color="#C84B31", lw=1.25, ls="--", alpha=0.9, label="Fixed-grid PadGrid")
ax1.scatter([0.0, 1.0], [soh_k * 100.0, 80.0], color="#0F4D92", s=26, zorder=6)
ax1.text(0.97, 0.96, f"True RUL: {eo-99:.0f} | Pred: {fl_rul[p_i]:.0f} cyc\nExact Dirichlet pin: BDerr = 0.000 pp",
         transform=ax1.transAxes, ha="right", va="top", fontsize=6.5, fontweight="bold", color="#0F4D92",
         bbox=dict(boxstyle="round,pad=0.25", fc="#F0F6FC", ec="#1B6CA8", lw=0.7))
ax1.set_xlim(-0.02, 1.03)
ax1.set_ylim(78.0, 102.5)
ax1.set_xlabel(r"Normalized remaining life $s = (c - c_K) / \mathrm{RUL}$")
ax1.set_ylabel("SOH (%)")
ax1.set_title("1. Dual-Axis Unpadded Flow + s-Tube", fontweight="bold", color="#0F2A4A", pad=7)
ax1.legend(loc="lower left", fontsize=6.0, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#DDDDDD")

# --- Panel 2: Headline Accuracy & Speed Gains (5-seed Exch, 5-seed GroupKFold, Speedup) ---
ax2 = fig.add_subplot(gs[0, 1])
models_p2 = ["FlowBatt_PadGrid_CP", "DDIM_Diffusion_50", "LightGBM_Direct", "DualAxis_VanillaCFM_CP", "FlowLife_CP"]
labels_p2 = ["PadGrid\n(Fixed)", "DDIM-50\n(v-pred)", "LightGBM\n(Tree)", "DualAxis\n(Pinned)", "FlowLife-CP\n(Ours)"]
ex_vals = [ex100[m]["shape_rmse_pp_mean"] for m in models_p2]
gk_vals = [gk100[m]["shape_rmse_pp_mean"] for m in models_p2]

y_pos = np.arange(len(models_p2))
h = 0.36
cols_ex = ["#C84B31", "#8E44AD", "#7F8C8D", "#E67E22", "#0F4D92"]
ax2.barh(y_pos + h / 2, ex_vals, height=h, color=cols_ex, alpha=0.90, edgecolor="#222222", lw=0.5)
ax2.barh(y_pos - h / 2, gk_vals, height=h, color=cols_ex, alpha=0.40, hatch="///", edgecolor="#222222", lw=0.5)
for i in range(len(models_p2)):
    fw = "bold" if i == 4 else "normal"
    ax2.text(ex_vals[i] + 0.03, y_pos[i] + h / 2, f"{ex_vals[i]:.3f}", va="center", ha="left", fontsize=6.6, fontweight=fw, color="#111111")
    ax2.text(gk_vals[i] + 0.03, y_pos[i] - h / 2, f"{gk_vals[i]:.3f}", va="center", ha="left", fontsize=6.6, fontweight=fw, color="#333333")
ax2.set_yticks(y_pos)
ax2.set_yticklabels(labels_p2, fontsize=7.0)
ax2.set_xlim(0, 2.25)
ax2.set_xlabel("Remaining Shape RMSE (pp, lower is better)")
ax2.set_title("2. 5-Seed Accuracy & ODE Speedup", fontweight="bold", color="#0F2A4A", pad=7)
ax2.legend(handles=[
    Patch(facecolor="#6E6E6E", alpha=0.90, edgecolor="#222222", lw=0.5, label="Exchangeable (5-split)"),
    Patch(facecolor="#6E6E6E", alpha=0.40, hatch="///", edgecolor="#222222", lw=0.5, label="GroupKFold (5-split)"),
], loc="upper right", fontsize=6.2, frameon=True, facecolor="white", edgecolor="#DDDDDD")
spd4 = ode_dd["100"]["infer_ms_per_cell"] / ode_fl["4"]["infer_ms_per_cell"]
spd12 = ode_dd["100"]["infer_ms_per_cell"] / ode_fl["12"]["infer_ms_per_cell"]
pg_gain = ex100_p["FlowBatt_PadGrid_CP"]["shape_rmse_pp_gain_pct"]
da_gain = ex100_p["DualAxis_VanillaCFM_CP"]["shape_rmse_pp_gain_pct"]
ax2.text(
    0.98, 0.56,
    f"−{pg_gain:.1f}% vs PadGrid | −{da_gain:.1f}% vs Vanilla\n{spd12:.1f}×–{spd4:.1f}× faster than DDIM-100\n({ode_fl['4']['infer_ms_per_cell']:.2f}–{ode_fl['12']['infer_ms_per_cell']:.2f} ms/cell GPU)",
    transform=ax2.transAxes, ha="right", va="center", fontsize=6.4, fontweight="bold", color="#0F4D92",
    bbox=dict(boxstyle="round,pad=0.28", fc="#F0F6FC", ec="#1B6CA8", lw=0.7),
)

# --- Panel 3: Conformal Validity, Minority SNL Lift & Zero-Retrain Cross-Lab Recovery ---
ax3 = fig.add_subplot(gs[0, 2])
snl_glob = ex100["FlowLife_CP"]["by_cohort_mean"]["SNL"]["glob_picp90"] * 100.0
snl_loc = ex100["FlowLife_CP"]["by_cohort_mean"]["SNL"]["loc_picp90"] * 100.0
snl_lift = snl_loc - snl_glob
cats = ["PadGrid\nRaw MC", "DualAxis\nRaw MC", "Pointwise\nMarg-CP", "Guan-LCP\n(All Labs)", "Guan-LCP\n(SNL lift)", "LOLO→TJ\n(12 cal)", "LOLO→SNL\n(12 cal)"]
vals = [
    ex100["FlowBatt_PadGrid_MC"]["loc_jt_picp90_mean"] * 100.0,
    ex100["DualAxis_VanillaCFM_MC"]["loc_jt_picp90_mean"] * 100.0,
    ex100["FlowLife_CP"]["marg_cp_joint_picp90_mean"] * 100.0,
    ex100["FlowLife_CP"]["loc_jt_picp90_mean"] * 100.0,
    snl_loc,
    tj_fl["fewshot_12cell_target_cal_exchangeable"]["tgt_glob_jt_picp90"] * 100.0,
    snl_fl["fewshot_12cell_target_cal_exchangeable"]["tgt_glob_jt_picp90"] * 100.0,
]
c3 = ["#C84B31", "#E67E22", "#D4AC0D", "#0F4D92", "#1ABC9C", "#2980B9", "#1E8449"]
x3 = np.arange(len(cats))
ax3.axhline(90.0, color="#222222", ls="--", lw=0.95, label="90% nominal target")
ax3.bar(x3, vals, width=0.60, color=c3, edgecolor="#222222", lw=0.55)
ax3.plot([4 - 0.30, 4 + 0.30], [snl_glob, snl_glob], color="#C84B31", lw=1.7, ls="-", label=f"Global SNL ({snl_glob:.1f}%)")
ax3.annotate(f"+{snl_lift:.1f} pp", xy=(4, vals[4] + 1.5), xytext=(4, vals[4] + 13.0),
             ha="center", fontsize=6.5, fontweight="bold", color="#117864",
             arrowprops=dict(arrowstyle="->", color="#117864", lw=0.9))
for i, v in enumerate(vals):
    y_off = 2.0 if i != 4 else -9.0
    tcol = "white" if i == 4 else "#111111"
    ax3.text(i, v + y_off, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=tcol)
ax3.set_xticks(x3)
ax3.set_xticklabels(cats, fontsize=5.8, rotation=32, ha="right", rotation_mode="anchor")
ax3.set_ylim(0, 114)
ax3.set_ylabel("Simultaneous 90% coverage (%)")
ax3.set_title("3. Conformal Validity & Cross-Lab Rescue", fontweight="bold", color="#0F2A4A", pad=7)
ax3.legend(loc="upper left", fontsize=6.0, frameon=True, facecolor="white", edgecolor="#DDDDDD")

for ext in ("pdf", "svg", "png"):
    dpi = 300 if ext == "png" else None
    fig.savefig(OUT_DIR / f"Graphical_Abstract.{ext}", dpi=dpi)
plt.close(fig)
print("Saved V2 Graphical_Abstract.{pdf,svg,png} ->", OUT_DIR)
