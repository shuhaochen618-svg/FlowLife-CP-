#!/usr/bin/env python3
"""Deterministic V2 macro & LaTeX table exporter for FlowLife-CP -> Journal of Energy Storage.

Reads ONLY verified V2 RFC 8259 JSONs, flowlife_cache.npz, flowlife_manifest.json, and flowlife_paper_oof_seed42.npz.
Generates (under `--out-dir`, default `outputs/paper_macros/`):
  - macros_007.tex  (strictly ^[A-Za-z]+$)
  - tables/table1_datasets.tex
  - tables/table2_exch_k100.tex
  - tables/table3_groupkfold_k100.tex
  - tables/table4_ablations.tex
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Dict

import numpy as np
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "src"))
from flowlife_config import CACHE_DIR, FIGURES_DIR as FIG_SRC, RESULTS_DIR as RES_DIR  # noqa: E402

DEFAULT_OUT_DIR = REPO_ROOT / "outputs" / "paper_macros"

COHORTS = ["MATR", "Tongji", "SDU", "SNL"]
MODEL_ORDER = [
    "LightGBM_Direct",
    "ResMLP_Direct",
    "BiGRU_Seq2Traj",
    "PatchTransformer",
    "DDIM_Diffusion_50",
    "FlowBatt_PadGrid_MC",
    "FlowBatt_PadGrid_CP",
    "DualAxis_VanillaCFM_MC",
    "DualAxis_VanillaCFM_CP",
    "FlowLife_CP",
]
MODEL_TEX_NAME = {
    "LightGBM_Direct": r"\texttt{LightGBM\_Direct}",
    "ResMLP_Direct": r"\texttt{ResMLP\_Direct}",
    "BiGRU_Seq2Traj": r"\texttt{BiGRU\_Seq2Traj}",
    "PatchTransformer": r"\texttt{PatchTransformer}",
    "DDIM_Diffusion_50": r"\texttt{DDIM\_Diffusion\_50}",
    "FlowBatt_PadGrid_MC": r"\texttt{FlowBatt\_PadGrid\_MC}",
    "FlowBatt_PadGrid_CP": r"\texttt{FlowBatt\_PadGrid\_CP}",
    "DualAxis_VanillaCFM_MC": r"\texttt{DualAxis\_VanillaCFM\_MC}",
    "DualAxis_VanillaCFM_CP": r"\texttt{DualAxis\_VanillaCFM\_CP}",
    "FlowLife_CP": r"\textbf{\texttt{FlowLife-CP}}",
}


def fmt_int_comma(n: int) -> str:
    return f"{int(n):,}".replace(",", "{,}")


def fmt_float_comma(x: float, prec: int = 1) -> str:
    return f"{x:,.{prec}f}".replace(",", "{,}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export deterministic FlowLife-CP LaTeX macros and Tables 1-4.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for macros & tables.")
    args = parser.parse_args()
    JES_DIR = args.out_dir.expanduser().resolve()

    for sub in ("figures", "tables"):
        (JES_DIR / sub).mkdir(parents=True, exist_ok=True)

    # Copy vector PDFs fig2..fig8 if already generated (never touch fig1_framework.pdf)
    if FIG_SRC.is_dir():
        for pdf in sorted(FIG_SRC.glob("fig[2-9]_*.pdf")):
            shutil.copy2(pdf, JES_DIR / "figures" / pdf.name)

    man = json.loads((CACHE_DIR / "flowlife_manifest.json").read_text(encoding="utf-8"))
    main_j = json.loads((RES_DIR / "flowlife_paper_main_results.json").read_text(encoding="utf-8"))
    abl_j = json.loads((RES_DIR / "flowlife_paper_ablations_results.json").read_text(encoding="utf-8"))
    cache = np.load(CACHE_DIR / "flowlife_cache.npz", allow_pickle=True)
    oof = np.load(RES_DIR / "flowlife_paper_oof_seed42.npz", allow_pickle=True)

    macros: Dict[str, str] = {}

    def add(name: str, val: str) -> None:
        if not re.fullmatch(r"[A-Za-z]+", name):
            raise ValueError(f"Illegal non-letter macro name: {name}")
        if name in macros:
            raise ValueError(f"Duplicate macro name: {name}")
        macros[name] = str(val)

    # 1. Dataset, attrition & RPT-filtered rebound characteristics
    cohort_id = cache["cohort_id"]
    eol_arr = cache["eol_cycle"]
    knee_arr = cache["knee_cycle"]
    groups_arr = cache["replicate_group"]
    qv_early = cache["QV_early"]
    cell_names = cache["cell_names"]

    cohort_stats = {}
    for cid, cname in enumerate(COHORTS):
        mask = cohort_id == cid
        n_c = int(np.sum(mask))
        g_c = len(set(groups_arr[mask].tolist()))
        eols = eol_arr[mask]
        krs = knee_arr[mask] / eols
        mc = man["cohorts"][cname]
        eol_mmm = mc["eol_min_med_max"]
        cohort_stats[cname] = {
            "raw_total": mc["raw_total"],
            "n": n_c,
            "g": g_c,
            "eol_min": eol_mmm[0],
            "eol_med": eol_mmm[1],
            "eol_max": eol_mmm[2],
            "kr_med": float(np.median(krs)),
            "r05_filt_pct": mc["rebound_rpt_filtered"]["reb_gt05pp_pct"],
            "r15_filt_pct": mc["rebound_rpt_filtered"]["reb_gt15pp_pct"],
            "sust5_filt_pct": mc["rebound_rpt_filtered"]["sust5_gt05pp_pct"],
            "grid32_filt_pct": mc["rebound_rpt_filtered"]["grid32_step_gt05pp_pct"],
            "mono_floor_filt": mc["rebound_rpt_filtered"]["mono_floor_rmse_pp"],
            "r05_raw_pct": mc["rebound_raw"]["reb_gt05pp_pct"],
            "mono_floor_raw": mc["rebound_raw"]["mono_floor_rmse_pp"],
        }

    tot_n = int(man["total_cells"])
    raw_tot = int(man["raw_total_cells"])
    skip_tot = int(man["total_skipped_cells"])
    tot_g = int(man["n_unique_replicate_groups"])
    no_eol_tot = sum(man["cohorts"][c]["attrition_breakdown"]["no_eol_reached"] for c in COHORTS)
    short_tot = sum(man["cohorts"][c]["attrition_breakdown"]["n_cyc_lt_120"] for c in COHORTS)
    early_eol_tot = sum(man["cohorts"][c]["attrition_breakdown"]["eol_lt_120"] for c in COHORTS)
    early_soh50_tot = sum(man["cohorts"][c]["attrition_breakdown"]["eol_lt120_soh50_gt82"] for c in COHORTS)

    eol_min_all = float(np.min(eol_arr))
    eol_med_all = float(np.median(eol_arr))
    eol_max_all = float(np.max(eol_arr))
    eol_ratio = eol_max_all / eol_min_all
    src_max_eol = float(np.max(eol_arr[cohort_id != 3]))
    snl_extrap_ratio = eol_max_all / src_max_eol

    add("RawTotalCells", str(raw_tot))
    add("TotalCells", str(tot_n))
    add("TotalSkippedCells", str(skip_tot))
    add("TotalSkippedPct", f"{100.0 * skip_tot / raw_tot:.1f}")
    add("AttrNoEolCells", str(no_eol_tot))
    add("AttrShortRecCells", str(short_tot))
    add("AttrEarlyFailCells", str(early_eol_tot))
    add("AttrEarlyHealthyFifty", str(early_soh50_tot))
    add("TotalCellsKOneHundred", str(int(main_j["results_exchangeable_5fold_5seed"]["K=100"]["models"]["FlowLife_CP"]["n_cells"])))
    add("TotalGroups", str(tot_g))
    add("SourceCells", str(tot_n - cohort_stats["SNL"]["n"]))
    add("NonSduCells", str(tot_n - cohort_stats["SDU"]["n"]))
    n_k100_tot = int(main_j["results_exchangeable_5fold_5seed"]["K=100"]["models"]["FlowLife_CP"]["n_cells"])
    add("NonSduCellsKOneHundred", str(n_k100_tot - cohort_stats["SDU"]["n"]))
    add("TongjiSnlCells", str(cohort_stats["Tongji"]["n"] + cohort_stats["SNL"]["n"]))
    add("MatrCells", str(cohort_stats["MATR"]["n"]))
    add("TongjiCells", str(cohort_stats["Tongji"]["n"]))
    add("SduCells", str(cohort_stats["SDU"]["n"]))
    add("SnlCells", str(cohort_stats["SNL"]["n"]))
    add("MatrGroups", str(cohort_stats["MATR"]["g"]))
    add("TongjiGroups", str(cohort_stats["Tongji"]["g"]))
    add("SduGroups", str(cohort_stats["SDU"]["g"]))
    add("SnlGroups", str(cohort_stats["SNL"]["g"]))
    add("EolMinAll", f"{eol_min_all:.1f}")
    add("EolMedAll", f"{eol_med_all:.1f}")
    add("EolMaxAll", fmt_float_comma(eol_max_all, 1))
    add("EolSpanRatio", f"{eol_ratio:.1f}")
    add("SrcMaxEol", fmt_float_comma(src_max_eol, 1))
    add("SnlExtrapRatio", f"{snl_extrap_ratio:.2f}")
    add("SduKneeRatio", f"{cohort_stats['SDU']['kr_med']:.2f}")
    add("TongjiKneeRatio", f"{cohort_stats['Tongji']['kr_med']:.2f}")

    # RPT & Rebound macros (raw vs RPT-filtered!)
    add("SnlRptCells", str(man["cohorts"]["SNL"]["rpt_filtered_cells"]))
    add("SnlRptCellsPct", f"{man['cohorts']['SNL']['rpt_filtered_cells_pct']:.1f}")
    add("SnlRptCycles", str(man["cohorts"]["SNL"]["rpt_filtered_cycles"]))
    add("SnlRptCyclesPct", f"{man['cohorts']['SNL']['rpt_filtered_cycles_pct']:.2f}")
    add("SnlReboundRawPct", f"{cohort_stats['SNL']['r05_raw_pct']:.1f}")
    add("SnlReboundHalfPct", f"{cohort_stats['SNL']['r05_filt_pct'] + 1e-9:.1f}")
    add("SnlReboundOneHalfPct", f"{cohort_stats['SNL']['r15_filt_pct'] + 1e-9:.1f}")
    add("SnlSustFivePct", f"{cohort_stats['SNL']['sust5_filt_pct'] + 1e-9:.1f}")
    add("SnlGridIncPct", f"{cohort_stats['SNL']['grid32_filt_pct']:.1f}")
    add("SnlMonoFloorRaw", f"{cohort_stats['SNL']['mono_floor_raw']:.3f}")
    add("SnlMonoFloorFilt", f"{cohort_stats['SNL']['mono_floor_filt']:.3f}")
    add("OverallMonoFloorFilt", f"{man['overall_rebound_rpt_filtered']['mono_floor_pp']:.3f}")
    add("OverallReboundFiltPct", f"{man['overall_rebound_rpt_filtered']['reb_gt05pp']:.1f}")
    add("SduReboundHalfPct", f"{cohort_stats['SDU']['r05_filt_pct']:.1f}")
    add("SduSustFivePct", f"{cohort_stats['SDU']['sust5_filt_pct']:.1f}")
    add("SduGridIncPct", f"{cohort_stats['SDU']['grid32_filt_pct']:.1f}")

    # Model parameter counts
    fl_params = int(main_j["results_exchangeable_5fold_5seed"]["K=100"]["models"]["FlowLife_CP"]["params"])
    pad128_params = int(abl_j["part_a_ablations"]["exchangeable_5fold_5seed"]["K=100"]["variants"]["FlowBatt_PadGrid_M128"]["params"])
    add("FlowLifeParams", fmt_int_comma(fl_params))
    add("PadGridHighResParams", fmt_int_comma(pad128_params))
    add("PadGridParamRatio", f"{pad128_params / fl_params:.1f}")

    # 2. Exchangeable 5-seed K=100 & K=50
    ex100_sec = main_j["results_exchangeable_5fold_5seed"]["K=100"]
    ex50_sec = main_j["results_exchangeable_5fold_5seed"]["K=50"]
    ex100, ex100_p = ex100_sec["models"], ex100_sec["paired_vs_flowlife"]
    ex50, ex50_p = ex50_sec["models"], ex50_sec["paired_vs_flowlife"]

    fl100 = ex100["FlowLife_CP"]
    pg100 = ex100["FlowBatt_PadGrid_CP"]
    dd100 = ex100["DDIM_Diffusion_50"]
    lg100 = ex100["LightGBM_Direct"]
    da100 = ex100["DualAxis_VanillaCFM_CP"]
    bg100 = ex100["BiGRU_Seq2Traj"]
    pt100 = ex100["PatchTransformer"]
    rm100 = ex100["ResMLP_Direct"]

    add("ExchFlShapeRmse", f"{fl100['shape_rmse_pp_mean']:.4f}")
    add("ExchFlShapeRmseSd", f"{fl100['shape_rmse_pp_std']:.4f}")
    add("ExchFlFcrps", f"{fl100['f_crps_pp_mean']:.4f}")
    add("ExchFlEscore", f"{fl100['e_score_pp_mean']:.3f}")
    add("ExchFlRulMae", f"{fl100['rul_mae_mean']:.1f}")
    add("ExchFlRulCrps", f"{fl100['rul_crps_mean']:.2f}")
    add("ExchFlKneeMae", f"{fl100['knee_mae_mean']:.1f}")
    add("ExchFlKneeCrps", f"{fl100['knee_crps_mean']:.2f}")
    add("ExchFlRcUncens", f"{fl100['rc_rmse_pp_mean']:.2f}")
    add("ExchFlRcEol", f"{fl100['rc_eol_rmse_pp_mean']:.2f}")
    add("ExchFlBderr", f"{fl100['eol_bd_err_pp_mean']:.3f}")
    add("ExchFlTv", f"{fl100['tv_rough_pp_mean']:.2f}")
    add("ExchFlLocPicp", f"{fl100['loc_jt_picp90_mean']*100:.1f}")
    add("ExchFlGlobPicp", f"{fl100['glob_jt_picp90_mean']*100:.1f}")
    add("ExchFlMargPicp", f"{fl100['marg_cp_joint_picp90_mean']*100:.1f}")
    add("ExchFlLocMpiw", f"{fl100['loc_mpiw90_pp_mean']:.2f}")
    add("ExchFlGlobMpiw", f"{fl100['glob_mpiw90_pp_mean']:.2f}")
    add("ExchFlConstMpiw", f"{fl100['const_mpiw90_pp_mean']:.2f}")
    add("ExchFlConstGainPct", f"{(1.0 - fl100['loc_mpiw90_pp_mean']/fl100['const_mpiw90_pp_mean'])*100:.2f}")
    add("ExchFlWinkler", f"{fl100['loc_winkler90_pp_mean']:.2f}")
    add("ExchFlRulPicp", f"{fl100['rul_loc_picp90_mean']*100:.1f}")
    add("ExchFlInfPct", f"{fl100['loc_inf_rate_pct_mean']:.2f}")

    # Real-cycle uncertainty & proxy-free kernel macros (Exch K=100)
    add("ExchNoProxyPicp", f"{fl100['loc_noproxy_jt_picp90_mean']*100:.1f}")
    add("ExchNoProxySnlPicp", f"{fl100['by_cohort_mean']['SNL']['loc_noproxy_picp90']*100:.1f}")
    add("ExchNaiveRcPicp", f"{fl100['naive_rc_picp90_mean']*100:.1f}")
    add("ExchBonfRcPicp", f"{fl100['bonf_rc_picp90_mean']*100:.1f}")
    add("ExchBonfRcMpiw", f"{fl100['bonf_rc_mpiw90_pp_mean']:.2f}")
    add("ExchBonfRcMpiwClip", f"{fl100['bonf_rc_mpiw90_clip_pp_mean']:.2f}")
    nat100 = ex100_sec["flowbatt_padgrid_native_real_cycle_cp"]
    add("ExchNativePadGridGlobPicp", f"{nat100['native_rc_glob_picp90']*100:.1f}")
    add("ExchNativePadGridGlobMpiw", f"{nat100['native_rc_glob_mpiw90_pp']:.2f}")
    add("ExchNativePadGridLocPicp", f"{nat100['native_rc_loc_picp90']*100:.1f}")
    add("ExchNativePadGridLocMpiw", f"{nat100['native_rc_loc_mpiw90_pp']:.2f}")

    # Comparators Exch K=100
    add("ExchPgShapeRmse", f"{pg100['shape_rmse_pp_mean']:.4f}")
    add("ExchPgFcrps", f"{pg100['f_crps_pp_mean']:.4f}")
    add("ExchPgRulMae", f"{pg100['rul_mae_mean']:.1f}")
    add("ExchPgRcUncens", f"{pg100['rc_rmse_pp_mean']:.2f}")
    add("ExchPgRcEol", f"{pg100['rc_eol_rmse_pp_mean']:.2f}")
    add("ExchPgLocMpiw", f"{pg100['loc_mpiw90_pp_mean']:.2f}")
    add("ExchPgMcPicp", f"{ex100['FlowBatt_PadGrid_MC']['loc_jt_picp90_mean']*100:.1f}")
    add("ExchPgMcWinkler", f"{ex100['FlowBatt_PadGrid_MC']['loc_winkler90_pp_mean']:.2f}")
    add("ExchDaMcPicp", f"{ex100['DualAxis_VanillaCFM_MC']['loc_jt_picp90_mean']*100:.1f}")
    add("ExchDaMcWinkler", f"{ex100['DualAxis_VanillaCFM_MC']['loc_winkler90_pp_mean']:.2f}")
    add("ExchDaShapeRmse", f"{da100['shape_rmse_pp_mean']:.4f}")
    add("ExchDaFcrps", f"{da100['f_crps_pp_mean']:.4f}")
    add("ExchDaLocMpiw", f"{da100['loc_mpiw90_pp_mean']:.2f}")
    add("ExchDaWinkler", f"{da100['loc_winkler90_pp_mean']:.2f}")
    add("ExchDaTv", f"{da100['tv_rough_pp_mean']:.2f}")
    add("ExchDdShapeRmse", f"{dd100['shape_rmse_pp_mean']:.4f}")
    add("ExchDdFcrps", f"{dd100['f_crps_pp_mean']:.4f}")
    add("ExchDdRulMae", f"{dd100['rul_mae_mean']:.1f}")
    add("ExchDdLocMpiw", f"{dd100['loc_mpiw90_pp_mean']:.2f}")
    add("ExchLgFcrps", f"{lg100['f_crps_pp_mean']:.4f}")
    add("ExchLgRulMae", f"{lg100['rul_mae_mean']:.1f}")
    add("ExchLgRulMpiw", fmt_float_comma(lg100['rul_loc_mpiw90_mean'], 1))
    add("ExchLgGlobRulMpiw", fmt_float_comma(lg100['rul_glob_mpiw90_mean'], 1))
    add("ExchBiGruSnlPicp", f"{bg100['by_cohort_mean']['SNL']['loc_picp90']*100:.1f}")
    add("ExchBiGruLocMpiw", f"{bg100['loc_mpiw90_pp_mean']:.2f}")
    add("ExchFiftyLgFcrps", f"{ex50['LightGBM_Direct']['f_crps_pp_mean']:.4f}")
    add("ExchFiftyLgRulMpiw", fmt_float_comma(ex50['LightGBM_Direct']['rul_loc_mpiw90_mean'], 1))
    add("ExchFiftyLgGlobRulMpiw", fmt_float_comma(ex50['LightGBM_Direct']['rul_glob_mpiw90_mean'], 1))

    # Gains & Holm p-values at Exch K=100 (m=7 unique comparators!)
    add("ExchPgShapeRatio", f"{pg100['shape_rmse_pp_mean'] / fl100['shape_rmse_pp_mean']:.2f}")
    add("ExchGainLgRulPct", f"{ex100_p['LightGBM_Direct']['rul_ae_gain_pct']:.2f}")
    add("ExchLgRulExcessPct", f"{(lg100['rul_mae_mean'] / fl100['rul_mae_mean'] - 1.0) * 100.0:.1f}")
    add("ExchGainPgShapePct", f"{ex100_p['FlowBatt_PadGrid_CP']['shape_rmse_pp_gain_pct']:.2f}")
    add("ExchGainPgShapeShortPct", f"{ex100_p['FlowBatt_PadGrid_CP']['shape_rmse_pp_gain_pct']:.1f}")
    add("ExchGainPgFcrpsPct", f"{ex100_p['FlowBatt_PadGrid_CP']['f_crps_pp_gain_pct']:.2f}")
    add("ExchGainPgRulPct", f"{ex100_p['FlowBatt_PadGrid_CP']['rul_ae_gain_pct']:.2f}")
    add("ExchGainPgMpiwPct", f"{ex100_p['FlowBatt_PadGrid_CP']['loc_mpiw_pp_gain_pct']:.2f}")
    add("ExchGainPgPholm", f"{ex100_p['FlowBatt_PadGrid_CP']['shape_rmse_pp_p_holm']:.4f}")
    add("ExchGainPgMpiwPholm", f"{ex100_p['FlowBatt_PadGrid_CP']['loc_mpiw_pp_nb_p_holm']:.4f}")
    add("ExchGainDaShapePct", f"{ex100_p['DualAxis_VanillaCFM_CP']['shape_rmse_pp_gain_pct']:.2f}")
    add("ExchGainDaFcrpsPct", f"{ex100_p['DualAxis_VanillaCFM_CP']['f_crps_pp_gain_pct']:.2f}")
    add("ExchGainDaEsPct", f"{ex100_p['DualAxis_VanillaCFM_CP']['e_score_pp_gain_pct']:.2f}")
    add("ExchGainDaTvPct", f"{ex100_p['DualAxis_VanillaCFM_CP']['tv_rough_pp_gain_pct']:.2f}")
    add("ExchFlVsDaShapePholm", f"{ex100_p['DualAxis_VanillaCFM_CP']['shape_rmse_pp_p_holm']:.4f}")
    add("ExchFlVsDaFcrpsPholm", f"{ex100_p['DualAxis_VanillaCFM_CP']['f_crps_pp_p_holm']:.4f}")
    add("ExchGainDdShapePct", f"{ex100_p['DDIM_Diffusion_50']['shape_rmse_pp_gain_pct']:.2f}")
    add("ExchGainDdFcrpsPct", f"{ex100_p['DDIM_Diffusion_50']['f_crps_pp_gain_pct']:.2f}")
    add("ExchGainDdShapePholm", f"{ex100_p['DDIM_Diffusion_50']['shape_rmse_pp_p_holm']:.4f}")
    add("ExchAllSevenMaxShapePholm", f"{max(ex100_p[c]['shape_rmse_pp_p_holm'] for c in ex100_p):.4f}")
    add("ExchAllSevenMaxFcrpsPholm", f"{max(ex100_p[c]['f_crps_pp_p_holm'] for c in ex100_p):.4f}")
    add("ExchAllSevenMaxEsPholm", f"{max(ex100_p[c]['e_score_pp_p_holm'] for c in ex100_p):.4f}")

    # Cohort fairness Exch K=100 & K=50
    bc100 = fl100["by_cohort_mean"]
    bc50 = ex50["FlowLife_CP"]["by_cohort_mean"]
    add("ExchMatrGlobPicp", f"{bc100['MATR']['glob_picp90']*100:.1f}")
    add("ExchTongjiGlobPicp", f"{bc100['Tongji']['glob_picp90']*100:.1f}")
    add("ExchSnlGlobPicp", f"{bc100['SNL']['glob_picp90']*100:.1f}")
    add("ExchSnlLocPicp", f"{bc100['SNL']['loc_picp90']*100:.1f}")
    add("ExchSnlLiftPp", f"{(bc100['SNL']['loc_picp90']-bc100['SNL']['glob_picp90'])*100:.2f}")
    add("ExchSnlLiftShortPp", f"{(bc100['SNL']['loc_picp90']-bc100['SNL']['glob_picp90'])*100:.1f}")
    add("ExchGapDropPp", f"{fl100['glob_cohort_gap_pp_mean'] - fl100['loc_cohort_gap_pp_mean']:.2f}")

    # Exch K=50
    fl50 = ex50["FlowLife_CP"]
    add("ExchFiftyFlShapeRmse", f"{fl50['shape_rmse_pp_mean']:.4f}")
    add("ExchFiftyFlFcrps", f"{fl50['f_crps_pp_mean']:.4f}")
    add("ExchFiftyFlEscore", f"{fl50['e_score_pp_mean']:.3f}")
    add("ExchFiftyFlRulMae", f"{fl50['rul_mae_mean']:.1f}")
    add("ExchFiftyFlRulMape", f"{fl50['rul_mape_pct_mean']:.2f}")
    add("ExchFiftyFlRulCrps", f"{fl50['rul_crps_mean']:.2f}")
    add("ExchFiftyFlKneeMae", f"{fl50['knee_mae_mean']:.1f}")
    add("ExchFiftyFlRcUncens", f"{fl50['rc_rmse_pp_mean']:.2f}")
    add("ExchFiftyFlGlobPicp", f"{fl50['glob_jt_picp90_mean']*100:.1f}")
    add("ExchFiftyFlLocPicp", f"{fl50['loc_jt_picp90_mean']*100:.1f}")
    add("ExchFiftyFlMargPicp", f"{fl50['marg_cp_joint_picp90_mean']*100:.1f}")
    add("ExchFiftyFlRulPicp", f"{fl50['rul_loc_picp90_mean']*100:.1f}")
    add("ExchFiftySnlGlobPicp", f"{bc50['SNL']['glob_picp90']*100:.1f}")
    add("ExchFiftySnlLocPicp", f"{bc50['SNL']['loc_picp90']*100:.1f}")
    add("ExchFiftySnlLiftPp", f"{(bc50['SNL']['loc_picp90']-bc50['SNL']['glob_picp90'])*100:.2f}")
    add("ExchFiftyGapDropPp", f"{fl50['glob_cohort_gap_pp_mean'] - fl50['loc_cohort_gap_pp_mean']:.2f}")
    add("ExchFiftyDaShapeGainPct", f"{ex50_p['DualAxis_VanillaCFM_CP']['shape_rmse_pp_gain_pct']:.2f}")
    add("ExchFiftyDaShapePholm", f"{ex50_p['DualAxis_VanillaCFM_CP']['shape_rmse_pp_p_holm']:.4f}")
    add("ExchFiftyDaRulMae", f"{ex50['DualAxis_VanillaCFM_CP']['rul_mae_mean']:.1f}")
    add("ExchFiftyNeuralMaxPholm", f"{max(ex50_p[m]['shape_rmse_pp_p_holm'] for m in ['DualAxis_VanillaCFM_CP','DDIM_Diffusion_50','PatchTransformer','BiGRU_Seq2Traj','ResMLP_Direct','FlowBatt_PadGrid_CP']):.4f}")

    # 3. GroupKFold 5-seed K=100 & K=50 (with cluster-level bootstrap & Non-SDU breakdown!)
    gk100_sec = main_j["results_protocol_disjoint_groupkfold_5seed"]["K=100"]
    gk50_sec = main_j["results_protocol_disjoint_groupkfold_5seed"]["K=50"]
    gk100, gk100_p = gk100_sec["models"], gk100_sec["paired_vs_flowlife"]
    gk50, gk50_p = gk50_sec["models"], gk50_sec["paired_vs_flowlife"]

    gfl100 = gk100["FlowLife_CP"]
    gdd100 = gk100["DDIM_Diffusion_50"]
    grm100 = gk100["ResMLP_Direct"]
    gfl50 = gk50["FlowLife_CP"]
    gdd50 = gk50["DDIM_Diffusion_50"]
    grm50 = gk50["ResMLP_Direct"]

    add("GkFlShapeRmse", f"{gfl100['shape_rmse_pp_mean']:.4f}")
    add("GkFlShapeRmseSd", f"{gfl100['shape_rmse_pp_std']:.4f}")
    add("GkFlFcrps", f"{gfl100['f_crps_pp_mean']:.4f}")
    add("GkFlEscore", f"{gfl100['e_score_pp_mean']:.3f}")
    add("GkFlRulMae", f"{gfl100['rul_mae_mean']:.1f}")
    add("GkFlKneeMae", f"{gfl100['knee_mae_mean']:.1f}")
    add("GkFlRcUncens", f"{gfl100['rc_rmse_pp_mean']:.2f}")
    add("GkFlRcEol", f"{gfl100['rc_eol_rmse_pp_mean']:.2f}")
    add("GkFlLocPicp", f"{gfl100['loc_jt_picp90_mean']*100:.1f}")
    add("GkFlLocMpiw", f"{gfl100['loc_mpiw90_pp_mean']:.2f}")
    add("GkFlWinkler", f"{gfl100['loc_winkler90_pp_mean']:.2f}")
    add("GkFlInfPct", f"{gfl100['loc_inf_rate_pct_mean']:.2f}")
    add("GkFlRulInfPct", f"{gfl100['rul_loc_inf_rate_pct_mean']:.2f}")
    add("GkFlSnlGlobPicp", f"{gfl100['by_cohort_mean']['SNL']['glob_picp90']*100:.1f}")
    add("GkFlSnlLocPicp", f"{gfl100['by_cohort_mean']['SNL']['loc_picp90']*100:.1f}")
    add("GkFlSnlLiftPp", f"{(gfl100['by_cohort_mean']['SNL']['loc_picp90'] - gfl100['by_cohort_mean']['SNL']['glob_picp90'])*100:.2f}")
    add("GkNoProxyPicp", f"{gfl100['loc_noproxy_jt_picp90_mean']*100:.1f}")
    add("GkNoProxySnlPicp", f"{gfl100['by_cohort_mean']['SNL']['loc_noproxy_picp90']*100:.1f}")
    add("GkPgMcPicp", f"{gk100['FlowBatt_PadGrid_MC']['loc_jt_picp90_mean']*100:.1f}")
    add("GkDaMcPicp", f"{gk100['DualAxis_VanillaCFM_MC']['loc_jt_picp90_mean']*100:.1f}")
    add("GkBonfRcPicp", f"{gfl100['bonf_rc_picp90_mean']*100:.1f}")
    add("GkBonfRcMpiwClip", f"{gfl100['bonf_rc_mpiw90_clip_pp_mean']:.2f}")
    add("GkNativePadGridGlobMpiw", f"{gk100_sec['flowbatt_padgrid_native_real_cycle_cp']['native_rc_glob_mpiw90_pp']:.2f}")

    # Non-SDU grouped subset macros (GroupKFold)
    add("GkNonSduFlShape", f"{gfl100['by_subset_mean']['non_sdu_grouped']['shape_rmse_pp']:.4f}")
    add("GkNonSduFlFcrps", f"{gfl100['by_subset_mean']['non_sdu_grouped']['f_crps_pp']:.4f}")
    add("GkNonSduFlEs", f"{gfl100['by_subset_mean']['non_sdu_grouped']['e_score_pp']:.3f}")
    add("GkNonSduRmShape", f"{grm100['by_subset_mean']['non_sdu_grouped']['shape_rmse_pp']:.4f}")
    add("GkNonSduRmEs", f"{grm100['by_subset_mean']['non_sdu_grouped']['e_score_pp']:.3f}")
    add("GkFiftyNonSduFlShape", f"{gfl50['by_subset_mean']['non_sdu_grouped']['shape_rmse_pp']:.4f}")
    add("GkFiftyNonSduFlFcrps", f"{gfl50['by_subset_mean']['non_sdu_grouped']['f_crps_pp']:.4f}")
    add("GkFiftyNonSduFlEs", f"{gfl50['by_subset_mean']['non_sdu_grouped']['e_score_pp']:.3f}")
    add("GkFiftyNonSduRmShape", f"{grm50['by_subset_mean']['non_sdu_grouped']['shape_rmse_pp']:.4f}")
    add("GkFiftyNonSduRmFcrps", f"{grm50['by_subset_mean']['non_sdu_grouped']['f_crps_pp']:.4f}")

    add("GkGainLgShapePct", f"{gk100_p['LightGBM_Direct']['shape_rmse_pp_gain_pct']:.2f}")
    add("GkGainLgFcrpsPct", f"{gk100_p['LightGBM_Direct']['f_crps_pp_gain_pct']:.2f}")
    add("GkGainLgFcrpsPholm", f"{gk100_p['LightGBM_Direct']['f_crps_pp_p_holm']:.4f}")
    add("GkGainDaShapePct", f"{gk100_p['DualAxis_VanillaCFM_CP']['shape_rmse_pp_gain_pct']:.2f}")
    add("GkDaShapeRmse", f"{gk100['DualAxis_VanillaCFM_CP']['shape_rmse_pp_mean']:.4f}")
    add("GkGainDaShapePholm", f"{gk100_p['DualAxis_VanillaCFM_CP']['shape_rmse_pp_p_holm']:.4f}")
    add("GkGainDaFcrpsPct", f"{gk100_p['DualAxis_VanillaCFM_CP']['f_crps_pp_gain_pct']:.2f}")
    add("GkGainDaFcrpsPholm", f"{gk100_p['DualAxis_VanillaCFM_CP']['f_crps_pp_p_holm']:.4f}")
    add("GkGainDaTvPct", f"{gk100_p['DualAxis_VanillaCFM_CP']['tv_rough_pp_gain_pct']:.2f}")
    add("GkGainDdShapePct", f"{gk100_p['DDIM_Diffusion_50']['shape_rmse_pp_gain_pct']:.2f}")
    add("GkGainDdShapePholm", f"{gk100_p['DDIM_Diffusion_50']['shape_rmse_pp_p_holm']:.4f}")
    add("GkGainDdFcrpsPct", f"{gk100_p['DDIM_Diffusion_50']['f_crps_pp_gain_pct']:.2f}")
    add("GkGainPgShapePct", f"{gk100_p['FlowBatt_PadGrid_CP']['shape_rmse_pp_gain_pct']:.2f}")
    add("GkGainPgMpiwPct", f"{gk100_p['FlowBatt_PadGrid_CP']['loc_mpiw_pp_gain_pct']:.2f}")
    add("GkRmShapeRmse", f"{grm100['shape_rmse_pp_mean']:.4f}")
    add("GkRmFcrps", f"{grm100['f_crps_pp_mean']:.4f}")
    add("GkRmEscore", f"{grm100['e_score_pp_mean']:.3f}")
    add("GkRmLocMpiw", f"{grm100['loc_mpiw90_pp_mean']:.2f}")
    add("GkRmShapePholm", f"{gk100_p['ResMLP_Direct']['shape_rmse_pp_p_holm']:.4f}")
    add("GkDdRulMae", f"{gdd100['rul_mae_mean']:.1f}")
    add("GkDdLocMpiw", f"{gdd100['loc_mpiw90_pp_mean']:.2f}")
    add("GkBiGruEsPholm", f"{gk100_p['BiGRU_Seq2Traj']['e_score_pp_p_holm']:.4f}")
    add("GkPtEsPholm", f"{gk100_p['PatchTransformer']['e_score_pp_p_holm']:.4f}")

    # GroupKFold K=50
    add("GkFiftyFlShapeRmse", f"{gfl50['shape_rmse_pp_mean']:.4f}")
    add("GkFiftyFlFcrps", f"{gfl50['f_crps_pp_mean']:.4f}")
    add("GkFiftyFlEscore", f"{gfl50['e_score_pp_mean']:.3f}")
    add("GkFiftyFlRulMae", f"{gfl50['rul_mae_mean']:.1f}")
    add("GkFiftyFlKneeMae", f"{gfl50['knee_mae_mean']:.1f}")
    add("GkFiftyFlLocPicp", f"{gfl50['loc_jt_picp90_mean']*100:.1f}")
    add("GkFiftyFlLocMpiw", f"{gfl50['loc_mpiw90_pp_mean']:.2f}")
    add("GkFiftyFlWinkler", f"{gfl50['loc_winkler90_pp_mean']:.2f}")
    add("GkFiftyFlInfPct", f"{gfl50['loc_inf_rate_pct_mean']:.2f}")
    add("GkFiftyGainDaShapePct", f"{gk50_p['DualAxis_VanillaCFM_CP']['shape_rmse_pp_gain_pct']:.2f}")
    add("GkFiftyGainDaShapePholm", f"{gk50_p['DualAxis_VanillaCFM_CP']['shape_rmse_pp_p_holm']:.4f}")
    add("GkFiftyGainDaTvPct", f"{gk50_p['DualAxis_VanillaCFM_CP']['tv_rough_pp_gain_pct']:.2f}")
    add("GkFiftyGainDdShapePct", f"{gk50_p['DDIM_Diffusion_50']['shape_rmse_pp_gain_pct']:.2f}")
    add("GkFiftyGainDdShapePholm", f"{gk50_p['DDIM_Diffusion_50']['shape_rmse_pp_p_holm']:.4f}")

    # 4. Seed-42 OOF Diagnostics (Fig 4 & Fig 5f)
    cidx = oof["FlowLife_CP_K100__cell_idx"]
    soh_pred = oof["FlowLife_CP_K100__soh_pred"]
    soh_true = oof["FlowLife_CP_K100__soh_true"]
    rul_pred = oof["FlowLife_CP_K100__rul_pred"]
    knee_pred = oof["FlowLife_CP_K100__knee_pred"]
    loc_hw = oof["FlowLife_CP_K100__loc_hw"]
    rul_true = np.maximum(eol_arr[cidx] - 99.0, 1.0)
    knee_true = knee_arr[cidx]

    r2_rul = 1.0 - float(np.sum((rul_true - rul_pred) ** 2) / np.sum((rul_true - np.mean(rul_true)) ** 2))
    r2_knee = 1.0 - float(np.sum((knee_true - knee_pred) ** 2) / np.sum((knee_true - np.mean(knee_true)) ** 2))
    rul_mae_s42 = float(np.mean(np.abs(rul_true - rul_pred)))
    rul_med_s42 = float(np.median(np.abs(rul_true - rul_pred)))
    knee_mae_s42 = float(np.mean(np.abs(knee_true - knee_pred)))
    knee_med_s42 = float(np.median(np.abs(knee_true - knee_pred)))

    fl_rmse_cell = np.sqrt(np.mean((soh_pred[:, :31] - soh_true[:, :31]) ** 2, axis=1)) * 100.0
    pg_rmse_cell = np.sqrt(np.mean((oof["FlowBatt_PadGrid_CP_K100__soh_pred"][:, :31] - oof["FlowBatt_PadGrid_CP_K100__soh_true"][:, :31]) ** 2, axis=1)) * 100.0
    max_err_cell = np.max(np.abs(soh_pred[:, :31] - soh_true[:, :31]), axis=1) * 100.0
    mean_w_cell = np.mean(2.0 * loc_hw, axis=1) * 100.0
    rho_val, p_rho = spearmanr(mean_w_cell, max_err_cell)
    p_rho_exp = int(np.floor(np.log10(max(p_rho, 1e-300))))
    p_rho_mant = p_rho / (10.0 ** p_rho_exp)

    matr_pos = np.where(cohort_id[cidx] == 0)[0]
    r_sh_m = np.argsort(np.argsort(fl_rmse_cell[matr_pos]))
    r_ru_m = np.argsort(np.argsort(np.abs(rul_pred[matr_pos] - rul_true[matr_pos])))
    med_matr_pos = matr_pos[np.argsort(r_sh_m + r_ru_m)[len(matr_pos) // 2]]
    med_matr_cell = int(cidx[med_matr_pos])
    k50_cidx = oof["FlowLife_CP_K50__cell_idx"]
    k50_pos = int(np.where(k50_cidx == med_matr_cell)[0][0])
    matr_w_k100 = float(np.mean(2.0 * loc_hw[med_matr_pos]) * 100.0)
    matr_w_k50 = float(np.mean(2.0 * oof["FlowLife_CP_K50__loc_hw"][k50_pos]) * 100.0)
    tongji_med_w = float(np.median(mean_w_cell[cohort_id[cidx] == 1]))
    sdu_med_w = float(np.median(mean_w_cell[cohort_id[cidx] == 2]))

    add("OofRulRsq", f"{r2_rul:.3f}")
    add("OofRulMae", f"{rul_mae_s42:.1f}")
    add("OofRulMedAe", f"{rul_med_s42:.1f}")
    add("OofKneeRsq", f"{r2_knee:.3f}")
    add("OofKneeMae", f"{knee_mae_s42:.1f}")
    add("OofKneeMedAe", f"{knee_med_s42:.1f}")
    add("OofFlMedShapeRmse", f"{float(np.median(fl_rmse_cell)):.3f}")
    add("OofPgMedShapeRmse", f"{float(np.median(pg_rmse_cell)):.3f}")
    add("OofMatrTubeFifty", f"{matr_w_k50:.2f}")
    add("OofMatrTubeHundred", f"{matr_w_k100:.2f}")
    add("OofSpearmanRho", f"{rho_val:.3f}")
    add("OofSpearmanMant", f"{p_rho_mant:.1f}")
    add("OofSpearmanExp", str(p_rho_exp))
    add("OofTongjiMedWidth", f"{tongji_med_w:.2f}")
    add("OofSduMedWidth", f"{sdu_med_w:.2f}")

    # 5. Variable-K scan & Unified 5-Seed Single-Reference Ablations (Part A)
    vk = main_j["results_vark_scan_3seed"]
    add("VarKThirtyRul", f"{vk['K=30']['FlowLife_CP']['rul_mae']:.1f}")
    add("VarKEightyRul", f"{vk['K=80']['FlowLife_CP']['rul_mae']:.1f}")
    add("VarKHundredRul", f"{vk['K=100']['FlowLife_CP']['rul_mae']:.1f}")
    add("VarKThirtyShape", f"{vk['K=30']['FlowLife_CP']['shape_rmse_pp']:.4f}")
    add("VarKHundredShape", f"{vk['K=100']['FlowLife_CP']['shape_rmse_pp']:.4f}")
    add("VarKThirtyFcrps", f"{vk['K=30']['FlowLife_CP']['f_crps_pp']:.3f}")
    add("VarKHundredFcrps", f"{vk['K=100']['FlowLife_CP']['f_crps_pp']:.3f}")
    add("VarKThirtyMpiw", f"{vk['K=30']['FlowLife_CP']['loc_mpiw90_pp']:.2f}")
    add("VarKHundredMpiw", f"{vk['K=100']['FlowLife_CP']['loc_mpiw90_pp']:.2f}")
    vk_covs = [vk[k]["FlowLife_CP"]["loc_jt_picp90"] * 100.0 for k in ("K=30", "K=50", "K=80", "K=100")]
    add("VarKMinPicp", f"{min(vk_covs):.1f}")
    add("VarKMaxPicp", f"{max(vk_covs):.1f}")

    vk_abl = abl_j["part_a_ablations"]["exchangeable_5fold_5seed"]["vark_vs_fixedk100_scan"]
    add("FixedKThirtyRul", f"{vk_abl['K=30']['wo_VarK_FixedK100']['rul_mae']:.1f}")
    add("FixedKFiftyRul", f"{vk_abl['K=50']['wo_VarK_FixedK100']['rul_mae']:.1f}")

    ab_ex100 = abl_j["part_a_ablations"]["exchangeable_5fold_5seed"]["K=100"]
    ab_ex50 = abl_j["part_a_ablations"]["exchangeable_5fold_5seed"]["K=50"]
    ab_gk100 = abl_j["part_a_ablations"]["protocol_disjoint_groupkfold_5seed"]["K=100"]
    ab_gk50 = abl_j["part_a_ablations"]["protocol_disjoint_groupkfold_5seed"]["K=50"]

    add("AblVarKExchRulGainPct", f"{ab_ex100['paired_vs_full']['wo_VarK_FixedK100']['rul_ae_gain_pct']:.2f}")
    add("AblVarKExchFiftyShapePct", f"{ab_ex50['paired_vs_full']['wo_VarK_FixedK100']['shape_rmse_pp_gain_pct']:.2f}")
    add("AblVarKExchFiftyIncPct", f"{(ab_ex50['variants']['wo_VarK_FixedK100']['shape_rmse_pp_mean']/ab_ex50['variants']['FlowLife_CP_Full']['shape_rmse_pp_mean'] - 1.0)*100:.2f}")
    add("AblVarKGkRulGainPct", f"{ab_gk100['paired_vs_full']['wo_VarK_FixedK100']['rul_ae_gain_pct']:.2f}")
    add("AblVarKGkRulPholm", f"{ab_gk100['paired_vs_full']['wo_VarK_FixedK100']['rul_ae_p_holm']:.4f}")
    add("AblVarKGkShapeGainPct", f"{ab_gk100['paired_vs_full']['wo_VarK_FixedK100']['shape_rmse_pp_gain_pct']:.2f}")
    add("AblVarKGkPholm", f"{ab_gk100['paired_vs_full']['wo_VarK_FixedK100']['shape_rmse_pp_p_holm']:.4f}")
    add("AblSobolevExchShapePct", f"{ab_ex100['paired_vs_full']['wo_Sobolev_H1']['shape_rmse_pp_gain_pct']:.2f}")
    add("AblSobolevExchFcrpsPct", f"{ab_ex100['paired_vs_full']['wo_Sobolev_H1']['f_crps_pp_gain_pct']:.2f}")
    add("AblSobolevExchFcrpsIncPct", f"{(ab_ex100['variants']['wo_Sobolev_H1']['f_crps_pp_mean']/ab_ex100['variants']['FlowLife_CP_Full']['f_crps_pp_mean'] - 1.0)*100:.2f}")
    add("AblSobolevExchFcrpsPholm", f"{ab_ex100['paired_vs_full']['wo_Sobolev_H1']['f_crps_pp_p_holm']:.4f}")
    add("AblFullTv", f"{ab_ex100['variants']['FlowLife_CP_Full']['tv_rough_pp_mean']:.2f}")
    add("AblNoSobolevTv", f"{ab_ex100['variants']['wo_Sobolev_H1']['tv_rough_pp_mean']:.2f}")
    add("AblNoGpExchShapePct", f"{ab_ex100['paired_vs_full']['wo_C1_GP_Prior']['shape_rmse_pp_gain_pct']:.2f}")
    add("AblNoGpExchIncPct", f"{(ab_ex100['variants']['wo_C1_GP_Prior']['shape_rmse_pp_mean']/ab_ex100['variants']['FlowLife_CP_Full']['shape_rmse_pp_mean'] - 1.0)*100:.2f}")
    add("AblNoGpExchFcrpsPct", f"{ab_ex100['paired_vs_full']['wo_C1_GP_Prior']['f_crps_pp_gain_pct']:.2f}")
    add("AblNoGpExchFcrpsIncPct", f"{(ab_ex100['variants']['wo_C1_GP_Prior']['f_crps_pp_mean']/ab_ex100['variants']['FlowLife_CP_Full']['f_crps_pp_mean'] - 1.0)*100:.2f}")
    add("AblNoGpGkShapePct", f"{ab_gk100['paired_vs_full']['wo_C1_GP_Prior']['shape_rmse_pp_gain_pct']:.2f}")
    add("AblNoGpGkIncPct", f"{(ab_gk100['variants']['wo_C1_GP_Prior']['shape_rmse_pp_mean']/ab_gk100['variants']['FlowLife_CP_Full']['shape_rmse_pp_mean'] - 1.0)*100:.2f}")
    add("AblNoGpPholm", f"{ab_ex100['paired_vs_full']['wo_C1_GP_Prior']['shape_rmse_pp_p_holm']:.4f}")
    add("AblJointExchShapePct", f"{ab_ex100['paired_vs_full']['wo_GP_and_Sobolev']['shape_rmse_pp_gain_pct']:.2f}")
    add("AblJointExchIncPct", f"{(ab_ex100['variants']['wo_GP_and_Sobolev']['shape_rmse_pp_mean']/ab_ex100['variants']['FlowLife_CP_Full']['shape_rmse_pp_mean'] - 1.0)*100:.2f}")
    add("AblJointExchPholm", f"{ab_ex100['paired_vs_full']['wo_GP_and_Sobolev']['shape_rmse_pp_p_holm']:.4f}")
    add("AblJointTv", f"{ab_ex100['variants']['wo_GP_and_Sobolev']['tv_rough_pp_mean']:.2f}")
    add("AblJointExchFiftyShapePct", f"{ab_ex50['paired_vs_full']['wo_GP_and_Sobolev']['shape_rmse_pp_gain_pct']:.2f}")
    add("AblJointExchFiftyIncPct", f"{(ab_ex50['variants']['wo_GP_and_Sobolev']['shape_rmse_pp_mean']/ab_ex50['variants']['FlowLife_CP_Full']['shape_rmse_pp_mean'] - 1.0)*100:.2f}")
    add("AblJointExchFiftyPholm", f"{ab_ex50['paired_vs_full']['wo_GP_and_Sobolev']['shape_rmse_pp_p_holm']:.4f}")
    add("AblNoPinBdMin", f"{ab_ex100['variants']['wo_Dirichlet_Pinning']['eol_bd_err_pp_mean']:.3f}")
    add("AblNoPinBdMax", f"{ab_gk50['variants']['wo_Dirichlet_Pinning']['eol_bd_err_pp_mean']:.3f}")
    add("AblNoLogitExchShape", f"{ab_ex100['variants']['wo_Logit_Normal']['shape_rmse_pp_mean']:.4f}")
    add("AblNoLogitGkShape", f"{ab_gk100['variants']['wo_Logit_Normal']['shape_rmse_pp_mean']:.4f}")
    add("AblNoLogitGkFiftyPct", f"{ab_gk50['paired_vs_full']['wo_Logit_Normal']['shape_rmse_pp_gain_pct']:.2f}")
    add("AblNoLogitGkFiftyPholm", f"{ab_gk50['paired_vs_full']['wo_Logit_Normal']['shape_rmse_pp_p_holm']:.4f}")
    add("ExchUnifToGpGainPct", f"{(1.0 - ab_ex100['variants']['wo_Logit_Normal']['shape_rmse_pp_mean'] / da100['shape_rmse_pp_mean']) * 100.0:.1f}")
    add("GkUnifToGpGainPct", f"{(1.0 - ab_gk100['variants']['wo_Logit_Normal']['shape_rmse_pp_mean'] / gk100['DualAxis_VanillaCFM_CP']['shape_rmse_pp_mean']) * 100.0:.1f}")
    add("FixedKFiftyFiveSeedRul", f"{ab_ex50['variants']['wo_VarK_FixedK100']['rul_mae_mean']:.1f}")

    # Unconfounded PostHoc_Isotonic vs Hard_Mono_Simplex_CLR
    add("AblIsoExchShape", f"{ab_ex100['variants']['PostHoc_Isotonic_FlowLife']['shape_rmse_pp_mean']:.4f}")
    add("AblIsoExchTv", f"{ab_ex100['variants']['PostHoc_Isotonic_FlowLife']['tv_rough_pp_mean']:.2f}")
    add("AblIsoExchMpiw", f"{ab_ex100['variants']['PostHoc_Isotonic_FlowLife']['loc_mpiw90_pp_mean']:.2f}")
    add("AblIsoGkShape", f"{ab_gk100['variants']['PostHoc_Isotonic_FlowLife']['shape_rmse_pp_mean']:.4f}")
    add("AblIsoSnlExchShape", f"{ab_ex100['variants']['PostHoc_Isotonic_FlowLife']['snl_shape_rmse_pp_mean']:.3f}")
    add("AblFullSnlExchShape", f"{ab_ex100['variants']['FlowLife_CP_Full']['snl_shape_rmse_pp_mean']:.3f}")
    add("AblHardMonoExchPct", f"{ab_ex100['paired_vs_full']['Hard_Mono_Simplex_CLR']['shape_rmse_pp_gain_pct']:.2f}")
    add("AblHardMonoExchIncPct", f"{(ab_ex100['variants']['Hard_Mono_Simplex_CLR']['shape_rmse_pp_mean']/ab_ex100['variants']['FlowLife_CP_Full']['shape_rmse_pp_mean'] - 1.0)*100:.2f}")
    add("AblHardMonoGkPct", f"{ab_gk100['paired_vs_full']['Hard_Mono_Simplex_CLR']['shape_rmse_pp_gain_pct']:.2f}")
    add("AblHardMonoGkIncPct", f"{(ab_gk100['variants']['Hard_Mono_Simplex_CLR']['shape_rmse_pp_mean']/ab_gk100['variants']['FlowLife_CP_Full']['shape_rmse_pp_mean'] - 1.0)*100:.2f}")
    add("AblHardMonoPholm", f"{ab_ex100['paired_vs_full']['Hard_Mono_Simplex_CLR']['shape_rmse_pp_p_holm']:.4f}")
    hm_snl_ex = ab_ex100["variants"]["Hard_Mono_Simplex_CLR"]["snl_shape_rmse_pp_mean"]
    fl_snl_ex = ab_ex100["variants"]["FlowLife_CP_Full"]["snl_shape_rmse_pp_mean"]
    hm_matr_ex = ab_ex100["variants"]["Hard_Mono_Simplex_CLR"]["by_cohort_mean"]["MATR"]["shape_rmse_pp"]
    fl_matr_ex = ab_ex100["variants"]["FlowLife_CP_Full"]["by_cohort_mean"]["MATR"]["shape_rmse_pp"]
    add("AblHardMonoSnlExchPct", f"{(hm_snl_ex / fl_snl_ex - 1.0)*100:.1f}")
    add("AblHardMonoMatrExchPct", f"{(hm_matr_ex / fl_matr_ex - 1.0)*100:.1f}")
    add("AblPadHighResExchPct", f"{ab_ex100['paired_vs_full']['FlowBatt_PadGrid_M128']['shape_rmse_pp_gain_pct']:.2f}")
    add("AblPadHighResGkPct", f"{ab_gk100['paired_vs_full']['FlowBatt_PadGrid_M128']['shape_rmse_pp_gain_pct']:.2f}")
    add("AblPadHighResMpiw", f"{ab_ex100['variants']['FlowBatt_PadGrid_M128']['loc_mpiw90_pp_mean']:.2f}")
    add("AblPadHighResShapePholm", f"{ab_ex100['paired_vs_full']['FlowBatt_PadGrid_M128']['shape_rmse_pp_p_holm']:.4f}")

    # 6. ODE vs Fixed v-Prediction DDIM Pareto (Part B)
    ode_fl = abl_j["part_b_ode_pareto"]["FlowLife_Heun"]
    ode_dd = abl_j["part_b_ode_pareto"]["DDIM_Diffusion"]
    add("OdeFlFourMs", f"{ode_fl['4']['infer_ms_per_cell']:.3f}")
    add("OdeFlFourMsShort", f"{ode_fl['4']['infer_ms_per_cell']:.2f}")
    add("OdeFlFourShape", f"{ode_fl['4']['shape_rmse_pp']:.4f}")
    add("OdeFlFourFcrps", f"{ode_fl['4']['f_crps_pp']:.4f}")
    add("OdeFlFourMpiw", f"{ode_fl['4']['loc_mpiw90_pp']:.2f}")
    add("OdeFlTwelveMs", f"{ode_fl['12']['infer_ms_per_cell']:.3f}")
    add("OdeFlTwelveMsShort", f"{ode_fl['12']['infer_ms_per_cell']:.2f}")
    add("OdeFlTwelveShape", f"{ode_fl['12']['shape_rmse_pp']:.4f}")
    add("OdeFlTwelveFcrps", f"{ode_fl['12']['f_crps_pp']:.4f}")
    add("OdeFlTwelveMpiw", f"{ode_fl['12']['loc_mpiw90_pp']:.2f}")
    add("OdeFlTwelveRul", f"{ode_fl['12']['rul_mae']:.1f}")
    add("OdeDdTenMs", f"{ode_dd['10']['infer_ms_per_cell']:.3f}")
    add("OdeDdTenShape", f"{ode_dd['10']['shape_rmse_pp']:.4f}")
    add("OdeSpeedupFourVsTen", f"{ode_dd['10']['infer_ms_per_cell']/ode_fl['4']['infer_ms_per_cell']:.1f}")
    add("OdeFourVsTenShapeGainPct", f"{(1.0 - ode_fl['4']['shape_rmse_pp']/ode_dd['10']['shape_rmse_pp'])*100.0:.1f}")
    add("OdeDdFiftyMs", f"{ode_dd['50']['infer_ms_per_cell']:.3f}")
    add("OdeDdHundredMs", f"{ode_dd['100']['infer_ms_per_cell']:.3f}")
    add("OdeDdHundredShape", f"{ode_dd['100']['shape_rmse_pp']:.4f}")
    add("OdeDdHundredFcrps", f"{ode_dd['100']['f_crps_pp']:.4f}")
    add("OdeDdHundredMpiw", f"{ode_dd['100']['loc_mpiw90_pp']:.2f}")
    add("OdeDdHundredRul", f"{ode_dd['100']['rul_mae']:.1f}")
    add("OdeSpeedupFour", f"{ode_dd['100']['infer_ms_per_cell']/ode_fl['4']['infer_ms_per_cell']:.1f}")
    add("OdeSpeedupFourVsFifty", f"{ode_dd['50']['infer_ms_per_cell']/ode_fl['4']['infer_ms_per_cell']:.1f}")
    add("OdeSpeedupTwelve", f"{ode_dd['100']['infer_ms_per_cell']/ode_fl['12']['infer_ms_per_cell']:.1f}")
    add("OdeSpeedupTwelveVsFifty", f"{ode_dd['50']['infer_ms_per_cell']/ode_fl['12']['infer_ms_per_cell']:.1f}")

    # 7. Complete 4-Lab LOLO (Part C)
    lolo = abl_j["part_c_lolo_all4"]
    snl_k100 = lolo["to_SNL"]["K=100"]
    fl_snl_zs = snl_k100["models"]["FlowLife_CP"]["zero_shot_source_cal"]
    fl_snl_fsg = snl_k100["models"]["FlowLife_CP"]["fewshot_12cell_target_cal_group_disjoint"]
    fl_snl_fse = snl_k100["models"]["FlowLife_CP"]["fewshot_12cell_target_cal_exchangeable"]
    pg_snl_fsg = snl_k100["models"]["FlowBatt_PadGrid"]["fewshot_12cell_target_cal_group_disjoint"]
    bd = snl_k100["flowlife_snl_breakdown"]

    add("CrossFlRulMae", f"{fl_snl_zs['rul_mae']:.1f}")
    add("CrossFlShape", f"{fl_snl_zs['shape_rmse_pp']:.3f}")
    add("CrossFlFcrps", f"{fl_snl_zs['f_crps_pp']:.3f}")
    add("CrossBigruShape", f"{snl_k100['models']['BiGRU_Seq2Traj']['zero_shot_source_cal']['shape_rmse_pp']:.3f}")
    add("CrossDaShape", f"{snl_k100['models']['DualAxis_VanillaCFM']['zero_shot_source_cal']['shape_rmse_pp']:.3f}")
    add("CrossLgRulMae", f"{snl_k100['models']['LightGBM_Direct']['zero_shot_source_cal']['rul_mae']:.1f}")
    add("CrossFlMcPicp", f"{fl_snl_zs['mc_raw_jt_picp90']*100:.1f}")
    add("CrossFlSrcGlobPicp", f"{fl_snl_zs['src_glob_jt_picp90']*100:.1f}")
    add("CrossFlSrcLocPicp", f"{fl_snl_zs['src_loc_jt_picp90']*100:.1f}")
    add("CrossFlSrcInfPct", f"{fl_snl_zs['src_loc_inf_rate_pct']:.1f}")
    add("CrossTgtCalMin", str(int(fl_snl_fsg["fewshot_cal_n_min"])))
    add("CrossTgtCalMax", str(int(fl_snl_fsg["fewshot_cal_n_max"])))
    add("CrossTgtCalMean", f"{fl_snl_fsg['fewshot_cal_n_mean']:.1f}")
    add("CrossTgtGlobPicp", f"{fl_snl_fsg['tgt_glob_jt_picp90']*100:.1f}")
    add("CrossTgtGlobMpiw", f"{fl_snl_fsg['tgt_glob_mpiw90_pp']:.2f}")
    add("CrossTgtExchPicp", f"{fl_snl_fse['tgt_glob_jt_picp90']*100:.1f}")
    add("CrossTgtExchMpiw", f"{fl_snl_fse['tgt_glob_mpiw90_pp']:.2f}")
    add("CrossPgTgtMpiw", f"{pg_snl_fsg['tgt_glob_mpiw90_pp']:.2f}")
    add("CrossPgTgtRatio", f"{pg_snl_fsg['tgt_glob_mpiw90_pp']/fl_snl_fsg['tgt_glob_mpiw90_pp']:.2f}")
    pg_snl_fse = snl_k100["models"]["FlowBatt_PadGrid"]["fewshot_12cell_target_cal_exchangeable"]
    add("CrossSnlPgExchRatio", f"{pg_snl_fse['tgt_glob_mpiw90_pp']/fl_snl_fse['tgt_glob_mpiw90_pp']:.2f}")
    add("CrossSduBigruShape", f"{lolo['to_SDU']['K=100']['models']['BiGRU_Seq2Traj']['zero_shot_source_cal']['shape_rmse_pp']:.3f}")
    all4_exch_picps = [lolo[lk]["K=100"]["models"]["FlowLife_CP"]["fewshot_12cell_target_cal_exchangeable"]["tgt_glob_jt_picp90"]*100.0 for lk in ("to_Tongji", "to_SNL", "to_SDU", "to_MATR")]
    all4_grp_picps = [lolo[lk]["K=100"]["models"]["FlowLife_CP"]["fewshot_12cell_target_cal_group_disjoint"]["tgt_glob_jt_picp90"]*100.0 for lk in ("to_Tongji", "to_SNL", "to_SDU", "to_MATR")]
    add("CrossAllExchMinPicp", f"{min(all4_exch_picps):.1f}")
    add("CrossAllExchMaxPicp", f"{max(all4_exch_picps):.1f}")
    add("CrossAllGrpMinPicp", f"{min(all4_grp_picps):.1f}")
    add("CrossAllGrpMaxPicp", f"{max(all4_grp_picps):.1f}")
    add("CrossTgtRulPicp", f"{fl_snl_fsg['tgt_rul_picp90']*100:.1f}")
    add("CrossTgtRulMpiw", fmt_float_comma(fl_snl_fsg['tgt_rul_mpiw90'], 1))
    add("CrossNmcShape", f"{bd['by_chem']['NMC']['shape_rmse_pp']:.3f}")
    add("CrossNmcRul", f"{bd['by_chem']['NMC']['rul_mae']:.1f}")
    add("CrossNcaShape", f"{bd['by_chem']['NCA']['shape_rmse_pp']:.3f}")
    add("CrossNcaRul", f"{bd['by_chem']['NCA']['rul_mae']:.1f}")
    add("CrossLfpCount", str(int(bd['by_chem']['LFP']['n'])))
    add("CrossLfpRul", fmt_float_comma(bd['by_chem']['LFP']['rul_mae'], 1))
    add("CrossTempFifteenShape", f"{bd['by_temp']['15C']['shape_rmse_pp']:.3f}")
    add("CrossTempFifteenRul", f"{bd['by_temp']['15C']['rul_mae']:.1f}")
    add("CrossTempThirtyFiveShape", f"{bd['by_temp']['35C']['shape_rmse_pp']:.3f}")
    add("CrossTempThirtyFiveRul", f"{bd['by_temp']['35C']['rul_mae']:.1f}")

    # Additional 3 LOLO labs (Tongji, SDU, MATR at K=100)
    for lab_key, pref in [("to_Tongji", "CrossTongji"), ("to_SDU", "CrossSdu"), ("to_MATR", "CrossMatr")]:
        m_fl = lolo[lab_key]["K=100"]["models"]["FlowLife_CP"]
        m_pg = lolo[lab_key]["K=100"]["models"]["FlowBatt_PadGrid"]
        add(f"{pref}Shape", f"{m_fl['zero_shot_source_cal']['shape_rmse_pp']:.3f}")
        add(f"{pref}Rul", f"{m_fl['zero_shot_source_cal']['rul_mae']:.1f}")
        add(f"{pref}SrcGlobPicp", f"{m_fl['zero_shot_source_cal']['src_glob_jt_picp90']*100:.1f}")
        add(f"{pref}SrcLocPicp", f"{m_fl['zero_shot_source_cal']['src_loc_jt_picp90']*100:.1f}")
        add(f"{pref}FsExchPicp", f"{m_fl['fewshot_12cell_target_cal_exchangeable']['tgt_glob_jt_picp90']*100:.1f}")
        add(f"{pref}FsExchMpiw", f"{m_fl['fewshot_12cell_target_cal_exchangeable']['tgt_glob_mpiw90_pp']:.2f}")
        add(f"{pref}FsGrpPicp", f"{m_fl['fewshot_12cell_target_cal_group_disjoint']['tgt_glob_jt_picp90']*100:.1f}")
        add(f"{pref}PgFsMpiw", f"{m_pg['fewshot_12cell_target_cal_exchangeable']['tgt_glob_mpiw90_pp']:.2f}")
        add(f"{pref}PgRatio", f"{m_pg['fewshot_12cell_target_cal_exchangeable']['tgt_glob_mpiw90_pp']/m_fl['fewshot_12cell_target_cal_exchangeable']['tgt_glob_mpiw90_pp']:.2f}")

    # 8. Multi-Seed XAI & Attention (Part D)
    xai = abl_j["part_d_xai"]
    dqv = xai["group_permutation_importance"]["Early_dQV_Shift"]
    soh_g = xai["group_permutation_importance"]["SOH_Slope_Accel"]
    crate_g = xai["group_permutation_importance"]["CRate_Duration"]
    add("XaiDqvRul", f"{dqv['d_rul_mae_mean']:.1f}")
    add("XaiDqvRulSd", f"{dqv['d_rul_mae_std']:.1f}")
    add("XaiDqvShape", f"{dqv['d_shape_rmse_pp_mean']:.3f}")
    add("XaiDqvShapeSd", f"{dqv['d_shape_rmse_pp_std']:.3f}")
    add("XaiSohShape", f"{soh_g['d_shape_rmse_pp_mean']:.3f}")
    add("XaiSohShapeSd", f"{soh_g['d_shape_rmse_pp_std']:.3f}")
    add("XaiSohFcrps", f"{soh_g['d_f_crps_pp_mean']:.3f}")
    add("XaiSohFcrpsSd", f"{soh_g['d_f_crps_pp_std']:.3f}")
    add("XaiSohRul", f"{soh_g['d_rul_mae_mean']:.1f}")
    add("XaiSohRulSd", f"{soh_g['d_rul_mae_std']:.1f}")
    add("XaiCrateShape", f"{crate_g['d_shape_rmse_pp_mean']:.3f}")
    add("XaiCrateRul", f"{crate_g['d_rul_mae_mean']:.1f}")

    idx_short = int(np.where(cell_names == "MATR_b4c9")[0][0]) if np.any(cell_names == "MATR_b4c9") else int(np.where([("b4c9" in str(n)) for n in cell_names])[0][0])
    idx_long = int(np.where(cell_names == "MATR_b3c39")[0][0]) if np.any(cell_names == "MATR_b3c39") else int(np.where([("b3c39" in str(n)) for n in cell_names])[0][0])
    dq_short = (qv_early[idx_short, 9:100, :] - qv_early[idx_short, 9:10, :]) * 100.0
    dq_long = (qv_early[idx_long, 9:100, :] - qv_early[idx_long, 9:10, :]) * 100.0
    add("XaiShortEol", f"{float(eol_arr[idx_short]):.0f}")
    add("XaiLongEol", fmt_int_comma(int(round(float(eol_arr[idx_long])))))
    add("XaiShortValleyPct", f"{float(np.nanmin(dq_short)):.2f}")
    add("XaiLongValleyPct", f"{float(np.nanmin(dq_long)):.2f}")

    attn = xai["cycle_attention_k100"]["by_cohort_mean"]
    add("AttnSnlEarlyPct", f"{sum(attn['SNL'][:10])*100:.1f}")
    add("AttnMatrMidPct", f"{sum(attn['MATR'][10:50])*100:.1f}")
    add("AttnTongjiLatePct", f"{sum(attn['Tongji'][50:90])*100:.1f}")
    add("AttnSduLatePct", f"{sum(attn['SDU'][50:90])*100:.1f}")

    # Write macros_007.tex
    macro_lines = [
        "% Auto-generated by step_export_macros_007.py (V2) from verified RFC 8259 JSONs and flowlife_cache.npz.",
        "% Strict pure-letter macro names (^[A-Za-z]+$) — ZERO hardcoded empirical values in manuscript prose.",
        "",
    ]
    for k, v in macros.items():
        macro_lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    (JES_DIR / "macros_007.tex").write_text("\n".join(macro_lines) + "\n", encoding="utf-8")

    # Export Table 1 (Dataset summary with RPT-filtered rebound + transparent raw attrition!)
    t1_meta = {
        "MATR": ("LFP / Graphite (18650)", r"$30\,^\circ\mathrm{C}$"),
        "Tongji": ("NMC-811 / NCA (18650)", r"$25$--$45\,^\circ\mathrm{C}$"),
        "SDU": ("NMC (18650)", r"$25\,^\circ\mathrm{C}$"),
        "SNL": ("NMC, NCA, LFP (18650)", r"$15$--$35\,^\circ\mathrm{C}$"),
    }
    t1_cell_macro = {"MATR": r"\MatrCells", "Tongji": r"\TongjiCells", "SDU": r"\SduCells", "SNL": r"\SnlCells"}
    t1_grp_macro = {"MATR": r"\MatrGroups", "Tongji": r"\TongjiGroups", "SDU": r"\SduGroups", "SNL": r"\SnlGroups"}
    t1_rows = []
    for cname in COHORTS:
        st = cohort_stats[cname]
        chem, temp = t1_meta[cname]
        t1_rows.append(
            f"\\texttt{{{cname}}} & {t1_cell_macro[cname]} / {st['raw_total']} & {t1_grp_macro[cname]} & {chem} & {temp} & "
            f"{st['eol_min']:.1f} / {st['eol_med']:.1f} / {st['eol_max']:,.1f} & "
            f"{st['kr_med']:.2f} & {st['r05_filt_pct'] + 1e-9:.1f}\\% ({st['sust5_filt_pct'] + 1e-9:.1f}\\%) \\\\"
        )
    tot_kr = float(np.median(knee_arr / eol_arr))
    t1_tex = f"""\\begin{{table}}[htbp]
\\centering
\\caption{{Summary of the four public multi-laboratory lithium-ion battery aging cohorts ($N = \\TotalCells$ eligible cells out of \\RawTotalCells{{}} archived, $\\TotalGroups$ protocol/replicate groups).}}
\\label{{tab:datasets}}
\\footnotesize
\\setlength{{\\tabcolsep}}{{4.2pt}}
\\resizebox{{\\textwidth}}{{!}}{{%
\\begin{{tabular}}{{l c c l c c c c}}
\\toprule
Cohort & \\shortstack{{Kept / Raw\\\\Cells}} & Groups & Chemistry \\& Format & Temp. & \\shortstack{{EOL Min / Med / Max\\\\(cycles)}} & \\shortstack{{Med.\\\\$k/\\mathrm{{EOL}}$}} & \\shortstack{{RPT-Clean Rebound\\\\$>0.5\\,\\mathrm{{pp}}$ (Sust. $\\ge 5$ cyc)}} \\\\
\\midrule
{chr(10).join(t1_rows)}
\\midrule
\\textbf{{Total}} & \\textbf{{\\TotalCells{{}} / \\RawTotalCells}} & \\textbf{{\\TotalGroups}} & \\textbf{{Multi-chemistry (4 labs)}} & \\textbf{{$15$--$45\\,^\\circ\\mathrm{{C}}$}} & \\textbf{{\\EolMinAll{{}} / \\EolMedAll{{}} / \\EolMaxAll{{}}}} & \\textbf{{{tot_kr:.2f}}} & \\textbf{{\\OverallReboundFiltPct\\% ({man['overall_rebound_rpt_filtered']['sust5_gt05pp']:.1f}\\%)}} \\\\
\\bottomrule
\\end{{tabular}}}}
\\vspace{{2pt}}
\\begin{{flushleft}}\\footnotesize
\\textit{{Note:}} Attrition (\\TotalSkippedCells/\\RawTotalCells{{}} cells, \\TotalSkippedPct\\%) comprises \\AttrNoEolCells{{}} right-censored cells not reaching $80\\%$ SOH, \\AttrShortRecCells{{}} short recordings ($<120$ cycles), and \\AttrEarlyFailCells{{}} rapid-failure cells ($\\mathrm{{EOL}} < 120$; \\AttrEarlyHealthyFifty{{}} with $\\mathrm{{SOH}}(c_{{50}}) > 82\\%$). Operating-current filtering removes \\SnlRptCycles{{}} low-C-rate RPT checkup cycles (\\SnlRptCyclesPct\\%) across \\SnlRptCells/\\SnlCells{{}} \\texttt{{SNL}} cells while leaving \\texttt{{MATR}}, \\texttt{{Tongji}}, and \\texttt{{SDU}} untouched ($0.0\\%$). \\texttt{{MATR}}, \\texttt{{Tongji}}, and \\texttt{{SNL}} are grouped by protocol/replicate IDs ($\\MatrGroups$, $\\TongjiGroups$, $\\SnlGroups$ groups); \\texttt{{SDU}} lacks sibling metadata ($\\SduGroups$ singletons).
\\end{{flushleft}}
\\end{{table}}
"""
    (JES_DIR / "tables" / "table1_datasets.tex").write_text(t1_tex, encoding="utf-8")

    def bfmt(val: float, best_str: str, fmt_str: str, valid: bool = True) -> str:
        s = format(val, fmt_str)
        return f"\\textbf{{{s}}}" if (valid and s == best_str) else s

    # Export Table 2 (Exchangeable 5-seed K=100, unified pinning parity!)
    valid2 = {m: (ex100[m]["loc_jt_picp90_mean"] * 100.0 >= 85.0) for m in MODEL_ORDER}
    best2 = {
        "shape": format(min(ex100[m]["shape_rmse_pp_mean"] for m in MODEL_ORDER), ".4f"),
        "fcrps": format(min(ex100[m]["f_crps_pp_mean"] for m in MODEL_ORDER), ".4f"),
        "es": format(min(ex100[m]["e_score_pp_mean"] for m in MODEL_ORDER), ".3f"),
        "rul": format(min(ex100[m]["rul_mae_mean"] for m in MODEL_ORDER), ".1f"),
        "knee": format(min(ex100[m]["knee_mae_mean"] for m in MODEL_ORDER), ".1f"),
        "rceol": format(min(ex100[m]["rc_eol_rmse_pp_mean"] for m in MODEL_ORDER), ".2f"),
        "mpiw": format(min(ex100[m]["loc_mpiw90_pp_mean"] for m in MODEL_ORDER if valid2[m]), ".2f"),
        "wink": format(min(ex100[m]["loc_winkler90_pp_mean"] for m in MODEL_ORDER if valid2[m]), ".2f"),
    }
    t2_rows = []
    for m in MODEL_ORDER:
        d = ex100[m]
        v = valid2[m]
        prefix = "\\midrule\n" if m == "FlowLife_CP" else ""
        t2_rows.append(
            f"{prefix}{MODEL_TEX_NAME[m]} & "
            f"{bfmt(d['shape_rmse_pp_mean'], best2['shape'], '.4f')} $\\pm$ {d['shape_rmse_pp_std']:.4f} & "
            f"{bfmt(d['f_crps_pp_mean'], best2['fcrps'], '.4f')} & "
            f"{bfmt(d['e_score_pp_mean'], best2['es'], '.3f')} & "
            f"{bfmt(d['rul_mae_mean'], best2['rul'], '.1f')} & "
            f"{bfmt(d['knee_mae_mean'], best2['knee'], '.1f')} & "
            f"{bfmt(d['rc_eol_rmse_pp_mean'], best2['rceol'], '.2f')} & "
            f"{d['loc_jt_picp90_mean']*100:.1f}\\% & "
            f"{bfmt(d['loc_mpiw90_pp_mean'], best2['mpiw'], '.2f', valid=v)} & "
            f"{bfmt(d['loc_winkler90_pp_mean'], best2['wink'], '.2f', valid=v)} \\\\"
        )
    t2_tex = f"""\\begin{{table}}[htbp]
\\centering
\\caption{{Multi-laboratory benchmark under label-blind exchangeable five-fold CV at $K = 100$ (5 independent splits/seeds, $N = \\TotalCellsKOneHundred$; see Fig.~\\ref{{fig:benchmark}}a for $K = 50$).}}
\\label{{tab:exch_k100}}
\\footnotesize
\\setlength{{\\tabcolsep}}{{3.8pt}}
\\resizebox{{\\textwidth}}{{!}}{{%
\\begin{{tabular}}{{l c c c c c c c c c}}
\\toprule
Model & \\shortstack{{Shape RMSE\\\\(pp) $\\downarrow$}} & \\shortstack{{F-CRPS\\\\(pp) $\\downarrow$}} & \\shortstack{{Energy Score\\\\(pp) $\\downarrow$}} & \\shortstack{{RUL MAE\\\\(cyc) $\\downarrow$}} & \\shortstack{{Knee MAE\\\\(cyc) $\\downarrow$}} & \\shortstack{{$\\mathrm{{RC\\text{{-}}RMSE}}_{{\\mathrm{{eol}}}}$\\\\(pp) $\\downarrow$}} & \\shortstack{{Jt-PICP90\\\\(\\%)}} & \\shortstack{{Loc-MPIW90\\\\(pp) $\\downarrow$}} & \\shortstack{{Winkler90\\\\(pp) $\\downarrow$}} \\\\
\\midrule
{chr(10).join(t2_rows)}
\\bottomrule
\\end{{tabular}}}}
\\vspace{{2pt}}
\\begin{{flushleft}}\\footnotesize
\\textit{{Note:}} All dual-axis comparators enforce identical analytical right-endpoint pinning ($\\mathrm{{BDerr}} = 0.000\\,\\mathrm{{pp}}$); \\texttt{{DDIM\\_Diffusion\\_50}} uses clean $v$-prediction with $\\bar{{\\alpha}}_t \\ge 10^{{-3}}$. Bold marks the best displayed value per column (ties bolded); Loc-MPIW90 and Winkler90 are bolded strictly among models achieving valid simultaneous coverage (Jt-PICP90 $\\ge 85\\%$). $\\mathrm{{RC\\text{{-}}RMSE}}_{{\\mathrm{{eol}}}}$ applies identical $0.80$-SOH post-predicted-EOL censoring to all models.
\\end{{flushleft}}
\\end{{table}}
"""
    (JES_DIR / "tables" / "table2_exch_k100.tex").write_text(t2_tex, encoding="utf-8")

    # Export Table 3 (GroupKFold 5-seed K=100, honest bolding without false footnote!)
    valid3 = {m: (gk100[m]["loc_jt_picp90_mean"] * 100.0 >= 85.0) for m in MODEL_ORDER}
    best3 = {
        "shape": format(min(gk100[m]["shape_rmse_pp_mean"] for m in MODEL_ORDER), ".4f"),
        "fcrps": format(min(gk100[m]["f_crps_pp_mean"] for m in MODEL_ORDER), ".4f"),
        "es": format(min(gk100[m]["e_score_pp_mean"] for m in MODEL_ORDER), ".3f"),
        "rul": format(min(gk100[m]["rul_mae_mean"] for m in MODEL_ORDER), ".1f"),
        "knee": format(min(gk100[m]["knee_mae_mean"] for m in MODEL_ORDER), ".1f"),
        "rceol": format(min(gk100[m]["rc_eol_rmse_pp_mean"] for m in MODEL_ORDER), ".2f"),
        "mpiw": format(min(gk100[m]["loc_mpiw90_pp_mean"] for m in MODEL_ORDER if valid3[m]), ".2f"),
        "wink": format(min(gk100[m]["loc_winkler90_pp_mean"] for m in MODEL_ORDER if valid3[m]), ".2f"),
    }
    t3_rows = []
    for m in MODEL_ORDER:
        d = gk100[m]
        v = valid3[m]
        prefix = "\\midrule\n" if m == "FlowLife_CP" else ""
        t3_rows.append(
            f"{prefix}{MODEL_TEX_NAME[m]} & "
            f"{bfmt(d['shape_rmse_pp_mean'], best3['shape'], '.4f')} $\\pm$ {d['shape_rmse_pp_std']:.4f} & "
            f"{bfmt(d['f_crps_pp_mean'], best3['fcrps'], '.4f')} & "
            f"{bfmt(d['e_score_pp_mean'], best3['es'], '.3f')} & "
            f"{bfmt(d['rul_mae_mean'], best3['rul'], '.1f')} & "
            f"{bfmt(d['knee_mae_mean'], best3['knee'], '.1f')} & "
            f"{bfmt(d['rc_eol_rmse_pp_mean'], best3['rceol'], '.2f')} & "
            f"{d['loc_jt_picp90_mean']*100:.1f}\\% & "
            f"{bfmt(d['loc_mpiw90_pp_mean'], best3['mpiw'], '.2f', valid=v)} & "
            f"{bfmt(d['loc_winkler90_pp_mean'], best3['wink'], '.2f', valid=v)} \\\\"
        )
    t3_tex = f"""\\begin{{table}}[htbp]
\\centering
\\caption{{Protocol- and replicate-disjoint GroupKFold benchmark at $K = 100$ (5 independent group-disjoint splits/seeds, $N = \\TotalCellsKOneHundred$, $\\TotalGroups$ groups; see Fig.~\\ref{{fig:benchmark}}d for $K = 50$).}}
\\label{{tab:groupkfold_k100}}
\\footnotesize
\\setlength{{\\tabcolsep}}{{3.8pt}}
\\resizebox{{\\textwidth}}{{!}}{{%
\\begin{{tabular}}{{l c c c c c c c c c}}
\\toprule
Model & \\shortstack{{Shape RMSE\\\\(pp) $\\downarrow$}} & \\shortstack{{F-CRPS\\\\(pp) $\\downarrow$}} & \\shortstack{{Energy Score\\\\(pp) $\\downarrow$}} & \\shortstack{{RUL MAE\\\\(cyc) $\\downarrow$}} & \\shortstack{{Knee MAE\\\\(cyc) $\\downarrow$}} & \\shortstack{{$\\mathrm{{RC\\text{{-}}RMSE}}_{{\\mathrm{{eol}}}}$\\\\(pp) $\\downarrow$}} & \\shortstack{{Jt-PICP90\\\\(\\%)}} & \\shortstack{{Loc-MPIW90\\\\(pp) $\\downarrow$}} & \\shortstack{{Winkler90\\\\(pp) $\\downarrow$}} \\\\
\\midrule
{chr(10).join(t3_rows)}
\\bottomrule
\\end{{tabular}}}}
\\vspace{{2pt}}
\\begin{{flushleft}}\\footnotesize
\\textit{{Note:}} Bold marks the best displayed value per column (ties bolded); Loc-MPIW90 and Winkler90 are bolded strictly among models achieving valid simultaneous coverage (Jt-PICP90 $\\ge 85\\%$). Statistical inference uses cluster-level paired bootstrap ($B = 10{{,}}000$) resampling the \\TotalGroups{{}} protocol/replicate groups; \\texttt{{FlowLife-CP}} OOD abstention rate is \\GkFlInfPct\\% (trajectories) and \\GkFlRulInfPct\\% (RUL).
\\end{{flushleft}}
\\end{{table}}
"""
    (JES_DIR / "tables" / "table3_groupkfold_k100.tex").write_text(t3_tex, encoding="utf-8")

    # Export Table 4 (UNIFIED 5-seed single-reference 10-variant ablations at K=100, ZERO Ref A/B split!)
    abl_rows_spec = [
        ("FlowLife_CP_Full", r"\textbf{FlowLife-CP (Full, Unified Ref)}"),
        ("wo_Sobolev_H1", r"w/o Sobolev-$H^1$ ($\lambda_{H^1}=0$)"),
        ("wo_C1_GP_Prior", r"w/o $C^1$-GP Prior (white noise + $H^1$)"),
        ("wo_GP_and_Sobolev", r"w/o $C^1$-GP \& Sobolev (Logit-Normal $t$)"),
        ("wo_Logit_Normal", r"w/o Logit-Normal ($t \sim \mathcal{U}(0,1)$)"),
        ("wo_Dirichlet_Pinning", r"w/o Dirichlet Pinning ($g(1)$ free)"),
        ("wo_VarK_FixedK100", r"w/o VarK (Fixed $K=100$ only)"),
        ("PostHoc_Isotonic_FlowLife", r"Post-Hoc Isotonic PAVA (on Full)"),
        ("Hard_Mono_Simplex_CLR", r"Hard Mono-Simplex CLR"),
        ("FlowBatt_PadGrid_M128", r"PadGrid High-Res ($M=128$, \PadGridHighResParams)"),
    ]

    def sig(pd: dict, key: str, pk: str, gk: str) -> str:
        if key not in pd:
            return ""
        p = pd[key].get(pk)
        g = pd[key].get(gk, 0.0)
        if p is None:
            return ""
        if p < 0.05 and g < 0:
            return "$^{\\dagger}$"
        if p < 0.005:
            return "$^{**}$"
        if p < 0.05:
            return "$^{*}$"
        return ""

    t4_rows = []
    for key, lbl in abl_rows_spec:
        de = ab_ex100["variants"][key]
        dg = ab_gk100["variants"][key]
        t4_rows.append(
            f"{lbl} & "
            f"{de['shape_rmse_pp_mean']:.4f}{sig(ab_ex100['paired_vs_full'], key, 'shape_rmse_pp_p_holm', 'shape_rmse_pp_gain_pct')} & "
            f"{de['f_crps_pp_mean']:.4f}{sig(ab_ex100['paired_vs_full'], key, 'f_crps_pp_p_holm', 'f_crps_pp_gain_pct')} & "
            f"{de['rul_mae_mean']:.1f}{sig(ab_ex100['paired_vs_full'], key, 'rul_ae_p_holm', 'rul_ae_gain_pct')} & "
            f"{de['tv_rough_pp_mean']:.2f} & "
            f"{de['loc_mpiw90_pp_mean']:.2f} & "
            f"{dg['shape_rmse_pp_mean']:.4f}{sig(ab_gk100['paired_vs_full'], key, 'shape_rmse_pp_p_holm', 'shape_rmse_pp_gain_pct')} & "
            f"{dg['f_crps_pp_mean']:.4f}{sig(ab_gk100['paired_vs_full'], key, 'f_crps_pp_p_holm', 'f_crps_pp_gain_pct')} & "
            f"{dg['eol_bd_err_pp_mean']:.3f} \\\\"
        )
    t4_tex = f"""\\begin{{table}}[htbp]
\\centering
\\caption{{Unified single-reference architectural, monotonicity, and representation ablations at $K = 100$ (5 independent splits/seeds, matched per-fold RNG; see Fig.~\\ref{{fig:ablations}}d--e).}}
\\label{{tab:ablations}}
\\footnotesize
\\setlength{{\\tabcolsep}}{{3.8pt}}
\\resizebox{{\\textwidth}}{{!}}{{%
\\begin{{tabular}}{{l c c c c c c c c}}
\\toprule
Variant & \\shortstack{{Exch Shape\\\\RMSE (pp) $\\downarrow$}} & \\shortstack{{Exch F-CRPS\\\\(pp) $\\downarrow$}} & \\shortstack{{Exch RUL\\\\MAE (cyc) $\\downarrow$}} & \\shortstack{{Exch Rough.\\\\(pp) $\\downarrow$}} & \\shortstack{{Exch Loc-\\\\MPIW90 (pp) $\\downarrow$}} & \\shortstack{{GK Shape\\\\RMSE (pp) $\\downarrow$}} & \\shortstack{{GK F-CRPS\\\\(pp) $\\downarrow$}} & \\shortstack{{GK BDerr\\\\(pp) $\\downarrow$}} \\\\
\\midrule
{chr(10).join(t4_rows)}
\\bottomrule
\\end{{tabular}}}}
\\vspace{{2pt}}
\\begin{{flushleft}}\\footnotesize
\\textit{{Note:}} All 9 variants are trained and evaluated against one unified 5-seed \\texttt{{FlowLife-CP}} reference under one unified $m = 9$ Holm-Bonferroni family ($B = 10{{,}}000$; cell-level bootstrap on Exchangeable, cluster-level group bootstrap on GroupKFold): $^*$~$p_{{\\mathrm{{Holm}}}} < 0.05$, $^{{**}}$~$p_{{\\mathrm{{Holm}}}} < 0.005$ (degradation vs.\\ full); $^{{\\dagger}}$~$p_{{\\mathrm{{Holm}}}} < 0.05$ where the variant slightly improved over the unconstrained full model (\\texttt{{Post-Hoc Isotonic PAVA}}, applied zero-cost to \\texttt{{FlowLife-CP}} outputs).
\\end{{flushleft}}
\\end{{table}}
"""
    (JES_DIR / "tables" / "table4_ablations.tex").write_text(t4_tex, encoding="utf-8")

    print(f"SUCCESS: Exported {len(macros)} pure-letter V2 macros -> {JES_DIR / 'macros_007.tex'}")
    print(f"SUCCESS: Exported 4 V2 booktabs tables -> {JES_DIR / 'tables'}")
    print(f"SUCCESS: Copied {len(list((JES_DIR / 'figures').glob('*.pdf')))} vector figure PDFs -> {JES_DIR / 'figures'}")


if __name__ == "__main__":
    main()
