"""Step 1: Strictly Read-Only, Zero-Leakage 4-Cohort Streaming Cache Builder for idea007 (FlowLife-CP V2).

Streams read-only directly from 01_BatteryLife/raw/{MATR,Tongji,SDU,SNL}.zip (NEVER modifies raw files!).
Produces:
  - data/cache_007/flowlife_cache.npz (< 20 MB lossless float32)
  - data/cache_007/flowlife_manifest.json (full cell counts, attrition reasons, raw vs. RPT-filtered rebound stats,
    5-fold exchangeable & protocol/replicate-disjoint split audits)

Zero-Leakage & Data Hygiene Guarantees (V2 Upgraded):
  1. Strict causal nameplate normalization: Q_ref = nominal_capacity_in_Ah (fallback: median first 10 cycles).
  2. Strict causal operating-current RPT filter: i_op = median(i_dch[5:25]) (< K_min=30); low-C-rate RPT checkup
     cycles (i_dch < 0.75 * i_op) are masked and linearly interpolated in ground-truth operating-rate `SOH_full`,
     and forward-filled causally at cycles >= 25 in `X_early` (ZERO future peek; 0.00% touch on MATR/Tongji/SDU!).
  3. Strict causal early voltage bounds [v_lo, v_hi] computed solely from cycles 0..4 for uniform [0, 1] Q(V) grid.
  4. Objective pure-geometric max perpendicular chord-distance knee-point c_knee (ZERO physics).
  5. Strictly LABEL-BLIND 5-fold outer CV assignments (5 independent splits for multi-seed expectation):
       - `fold_id_multi` [5, N] (`fold_id = fold_id_multi[0]`): cohort-stratified random 5-fold CV (exact CP exchangeability)
       - `fold_id_group_multi` [5, N] (`fold_id_group = fold_id_group_multi[0]`): replicate/protocol-disjoint GroupKFold
"""

from __future__ import annotations

import hashlib
import json
import pickle
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from hw_guard import GLOBAL_HW_GUARD  # noqa: E402  # MUST be imported BEFORE numpy/scipy!

import numpy as np  # noqa: E402
from scipy.ndimage import median_filter  # noqa: E402

from flowlife_config import (  # noqa: E402
    CACHE_DIR,
    COHORTS,
    EOL_THRESH,
    K_MAX,
    MIN_EOL_CYCLES,
    N_OUTER_FOLDS,
    QV_BINS,
    RAW_BL_DIR,
)

V_GRID = np.linspace(0.05, 0.95, QV_BINS, dtype=np.float32)
SPLIT_SEEDS_5 = [42, 123, 777, 2024, 3407]


def _clean_single_step_glitches(arr: np.ndarray, tol: float = 0.06) -> np.ndarray:
    """Remove isolated single-cycle hardware glitch spikes while preserving true fade and real capacity recovery."""
    if len(arr) < 7:
        return arr.copy()
    med = median_filter(arr, size=5, mode="nearest")
    out = arr.copy()
    bad = np.abs(out - med) > tol
    out[bad] = med[bad]
    return out


def _detect_geometric_knee(soh_to_eol: np.ndarray) -> float:
    """Pure geometric maximum perpendicular chord distance knee-point (Fermin-Cueto et al. 2020, 0% physics!)."""
    n = len(soh_to_eol)
    if n < 10:
        return float(n // 2)
    sm = median_filter(soh_to_eol, size=min(7, n if n % 2 == 1 else n - 1), mode="nearest")
    x = np.linspace(0.0, 1.0, n, dtype=np.float64)
    y0, y1 = float(sm[0]), float(sm[-1])
    y_norm = (sm - y1) / max(abs(y0 - y1), 1e-4)
    diff = y_norm - (1.0 - x)
    lo = max(1, int(0.10 * n))
    hi = max(lo + 1, int(0.92 * n))
    best_i = lo + int(np.argmax(diff[lo:hi]))
    return float(best_i)


def _extract_qv_curve(v: np.ndarray, i: np.ndarray, qd: np.ndarray, q_init: float, v_lo: float, v_hi: float) -> np.ndarray:
    """Pure empirical discharge cumulative capacity curve q(v_norm) on 32 uniform voltage bins in [0.05, 0.95]."""
    dch = (i < -0.02) & np.isfinite(v) & np.isfinite(qd)
    if int(np.sum(dch)) < 8:
        return np.zeros(QV_BINS, dtype=np.float32)
    vd = v[dch]
    qd_seg = qd[dch]
    vn = (vd - v_lo) / max(v_hi - v_lo, 0.2)
    order = np.argsort(vn, kind="mergesort")
    vn_s = vn[order]
    q_s = (qd_seg[order] / max(q_init, 1e-4)).astype(np.float64)
    if vn_s[-1] - vn_s[0] < 0.2:
        return np.zeros(QV_BINS, dtype=np.float32)
    q_interp = np.interp(V_GRID, vn_s, q_s)
    return np.clip(q_interp, 0.0, 1.3).astype(np.float32)


def _pava_nonincreasing(y: np.ndarray) -> np.ndarray:
    """Exact L2-optimal non-increasing isotonic regression (Pool Adjacent Violators Algorithm)."""
    n = len(y)
    # Pool adjacent violators for non-decreasing on -y, then negate
    vals = (-y.astype(np.float64)).copy()
    blocks_v: List[float] = []
    blocks_w: List[int] = []
    for v in vals:
        blocks_v.append(float(v))
        blocks_w.append(1)
        while len(blocks_v) >= 2 and blocks_v[-2] > blocks_v[-1]:
            w_new = blocks_w[-2] + blocks_w[-1]
            v_new = (blocks_v[-2] * blocks_w[-2] + blocks_v[-1] * blocks_w[-1]) / w_new
            blocks_v[-2] = v_new
            blocks_w[-2] = w_new
            blocks_v.pop()
            blocks_w.pop()
    out = np.empty(n, dtype=np.float64)
    pos = 0
    for v, w in zip(blocks_v, blocks_w):
        out[pos : pos + w] = -v
        pos += w
    return out


def _rebound_diagnostics_curve(soh_to_eol: np.ndarray, k_start: int = 50) -> Dict[str, float]:
    """Compute rigorous post-K rebound and irreducible monotone L2 floor diagnostics."""
    seg = soh_to_eol[min(k_start, len(soh_to_eol) - 1) :].astype(np.float64)
    run_min = np.minimum.accumulate(seg)
    reb = seg - run_min
    has_05pp = float(np.max(reb) > 0.005)
    has_15pp = float(np.max(reb) > 0.015)

    # Sustained >= 5 consecutive cycles with rebound > 0.5 pp above running minimum
    sust5 = 0.0
    cnt = 0
    for v in reb > 0.005:
        cnt = cnt + 1 if v else 0
        if cnt >= 5:
            sust5 = 1.0
            break

    # 32-pt normalized-life grid upward step > 0.5 pp (meaningful threshold, NOT 1e-9!)
    s_idx = np.linspace(min(k_start, len(soh_to_eol) - 1), len(soh_to_eol) - 1, 33)
    g32 = np.interp(s_idx, np.arange(len(soh_to_eol), dtype=np.float64), soh_to_eol.astype(np.float64))
    step_05pp = float(np.max(np.diff(g32)) > 0.005)

    # Irreducible L2 monotone projection RMSE floor (in SOH percentage points) on 32-pt grid
    g32_mono = _pava_nonincreasing(g32)
    mono_floor_pp = float(np.sqrt(np.mean(((g32 - g32_mono) * 100.0) ** 2)))
    return {
        "reb_gt05pp": has_05pp,
        "reb_gt15pp": has_15pp,
        "sust5_gt05pp": sust5,
        "grid32_step_gt05pp": step_05pp,
        "mono_floor_pp": mono_floor_pp,
    }


def _parse_cell_pkl(obj: dict, cohort_idx: int, stem: str) -> Tuple[Optional[Dict], str, Dict[str, int]]:
    cd = obj.get("cycle_data", [])
    n_cyc = len(cd)
    flags = {"eol_lt120_soh50_gt82": 0}
    if n_cyc < MIN_EOL_CYCLES:
        return None, "n_cyc_lt_120", flags

    # 1. Extract raw cycle-level discharge capacities & peak discharge currents across full life
    q_dch_all = np.zeros(n_cyc, dtype=np.float64)
    i_dch_all = np.full(n_cyc, np.nan, dtype=np.float64)
    for ci, c in enumerate(cd):
        qd = np.asarray(c.get("discharge_capacity_in_Ah", []), dtype=np.float64)
        q_dch_all[ci] = float(np.nanmax(qd)) if (len(qd) > 0 and np.any(np.isfinite(qd))) else np.nan
        ii = np.asarray(c.get("current_in_A", []), dtype=np.float64)
        ii = ii[np.isfinite(ii)]
        if len(ii) > 0:
            i_dch_all[ci] = float(abs(np.min(ii)))

    valid_q = np.isfinite(q_dch_all) & (q_dch_all > 0.05)
    if int(np.sum(valid_q[:15])) < 5:
        return None, "bad_early_capacity", flags

    # Standard strictly causal nameplate normalization: Q_ref = nominal_capacity_in_Ah
    q_nom = float(obj.get("nominal_capacity_in_Ah", 0.0) or 0.0)
    first_valid_vals = q_dch_all[:15][valid_q[:15]][:10]
    q_init_obs = float(np.median(first_valid_vals))
    q_init = q_nom if (np.isfinite(q_nom) and q_nom > 0.05) else q_init_obs
    if not np.isfinite(q_init) or q_init <= 0.05:
        return None, "bad_q_init", flags

    # Forward-fill isolated invalid cycles (strictly causal)
    soh_raw = q_dch_all / q_init
    last_good = float(q_init_obs / q_init)
    for ci in range(n_cyc):
        if np.isfinite(soh_raw[ci]) and 0.30 < soh_raw[ci] < 1.35:
            last_good = float(soh_raw[ci])
        else:
            soh_raw[ci] = last_good

    # Strictly causal operating-current RPT checkup detection (uses ONLY cycles 5..24 < K_min=30!)
    fin_i = i_dch_all[5 : min(25, n_cyc)]
    fin_i = fin_i[np.isfinite(fin_i) & (fin_i > 0.02)]
    i_op = float(np.median(fin_i)) if len(fin_i) > 0 else np.nan
    is_rpt = np.zeros(n_cyc, dtype=bool)
    if np.isfinite(i_op) and i_op > 0.05:
        is_rpt = np.isfinite(i_dch_all) & (i_dch_all < 0.75 * i_op)

    # Raw (unfiltered) cleaned curve strictly for manifest diagnostics
    soh_clean_raw = _clean_single_step_glitches(soh_raw, tol=0.06)

    # Operating-rate RPT-filtered ground-truth SOH trajectory
    soh_norpt = soh_raw.copy()
    if np.any(is_rpt):
        good_idx = np.where(~is_rpt)[0]
        if len(good_idx) >= 20:
            soh_norpt = np.interp(np.arange(n_cyc, dtype=np.float64), good_idx.astype(np.float64), soh_raw[good_idx])
    soh_clean = _clean_single_step_glitches(soh_norpt, tol=0.06)

    # Detect exact End-of-Life cycle on operating-rate RPT-filtered curve
    below = np.where(soh_clean[15:] <= EOL_THRESH)[0]
    if len(below) > 0:
        eol_idx = int(below[0] + 15)
        y_prev, y_curr = float(soh_clean[eol_idx - 1]), float(soh_clean[eol_idx])
        if y_prev > EOL_THRESH >= y_curr and (y_prev - y_curr) > 1e-6:
            eol_exact = float(eol_idx - 1) + (y_prev - EOL_THRESH) / (y_prev - y_curr)
        else:
            eol_exact = float(eol_idx)
    elif float(np.min(soh_clean[-5:])) <= EOL_THRESH + 0.008:
        eol_idx = n_cyc - 1
        eol_exact = float(eol_idx)
    else:
        return None, "no_eol_reached", flags

    if eol_idx < MIN_EOL_CYCLES:
        if soh_clean[49] > 0.82:
            flags["eol_lt120_soh50_gt82"] = 1
        return None, "eol_lt_120", flags

    soh_to_eol = soh_clean[: eol_idx + 1].astype(np.float32)
    soh_raw_to_eol = soh_clean_raw[: eol_idx + 1].astype(np.float32)
    knee_exact = _detect_geometric_knee(soh_to_eol)

    # 2. Extract STRICTLY CAUSAL early-cycle [0..K_MAX-1] voltage bounds from cycles 0..4 only
    v_early_5 = []
    for ci in range(min(5, n_cyc)):
        v_c = np.asarray(cd[ci].get("voltage_in_V", []), dtype=np.float64)
        v_c = v_c[np.isfinite(v_c)]
        if len(v_c) > 0:
            v_early_5.append(v_c)
    if not v_early_5:
        return None, "bad_early_voltage", flags
    v_cat5 = np.concatenate(v_early_5)
    v_lo = float(np.quantile(v_cat5, 0.01))
    v_hi = float(np.quantile(v_cat5, 0.99))
    v_span = max(v_hi - v_lo, 0.25)
    v_ref_init = float(np.median(v_cat5))

    # 3. Extract strictly causal early-cycle sequence tensor X_early [K_MAX, 16] and QV_early [K_MAX, QV_BINS]
    #    For ci >= 25 (strictly after causal i_op window 5..24, strictly < K_min=30), forward-fill SOH on low-C RPT cycles!
    X_early = np.zeros((K_MAX, 16), dtype=np.float32)
    QV_early = np.zeros((K_MAX, QV_BINS), dtype=np.float32)
    soh_early_causal = soh_raw[:K_MAX].copy()
    last_op_soh = float(soh_early_causal[0])
    for ci in range(K_MAX):
        if ci >= 25 and is_rpt[ci]:
            soh_early_causal[ci] = last_op_soh
        else:
            last_op_soh = float(soh_early_causal[ci])

    prev_soh = float(soh_early_causal[0])
    soh_0 = float(soh_early_causal[0])
    for ci in range(K_MAX):
        c = cd[ci]
        v = np.asarray(c.get("voltage_in_V", []), dtype=np.float64)
        i = np.asarray(c.get("current_in_A", []), dtype=np.float64)
        qd = np.asarray(c.get("discharge_capacity_in_Ah", []), dtype=np.float64)
        qc = np.asarray(c.get("charge_capacity_in_Ah", []), dtype=np.float64)
        t_s = np.asarray(c.get("time_in_s", []), dtype=np.float64)
        tc = c.get("temperature_in_C")
        t_arr = np.asarray(tc, dtype=np.float64) if (tc is not None and len(tc) > 0) else np.array([], dtype=np.float64)

        cur_soh = float(soh_early_causal[ci])
        d_soh = cur_soh - prev_soh
        prev_soh = cur_soh
        soh_drop = cur_soh - soh_0

        qc_max = float(np.nanmax(qc)) if (len(qc) > 0 and np.any(np.isfinite(qc))) else q_dch_all[ci]
        qc_norm = float(np.clip(qc_max / q_init, 0.3, 1.4)) if np.isfinite(qc_max) else cur_soh
        ce = float(np.clip(cur_soh / max(qc_norm, 0.1), 0.5, 1.2))

        dch = (i < -0.02) & np.isfinite(v) & np.isfinite(qd)
        if int(np.sum(dch)) >= 5:
            vd = v[dch]
            qd_d = qd[dch]
            dq_step = np.clip(np.diff(qd_d), 0.0, None)
            e_dch = float(np.sum(0.5 * (vd[1:] + vd[:-1]) * dq_step))
            e_norm = float(np.clip(e_dch / max(q_init * v_ref_init, 1e-3), 0.0, 2.0))
            vn = (vd - v_lo) / v_span
            v_mean_n = float(np.mean(vn))
            v_std_n = float(np.std(vn))
            vq10, vq50, vq90 = [float(x) for x in np.quantile(vn, [0.10, 0.50, 0.90])]
            t_dch = float(t_s[dch][-1] - t_s[dch][0]) if (len(t_s) == len(v) and np.all(np.isfinite(t_s[dch]))) else 0.0
            t_dch_log = float(np.log1p(max(t_dch, 0.0)))
        else:
            e_norm, v_mean_n, v_std_n, vq10, vq50, vq90, t_dch_log = cur_soh, 0.5, 0.1, 0.2, 0.5, 0.8, 7.0

        i_fin = i[np.isfinite(i)]
        i_chg_r = float(np.clip(np.max(i_fin) / q_init, 0.0, 15.0)) if len(i_fin) > 0 else 1.0
        i_dch_r = float(np.clip(abs(np.min(i_fin)) / q_init, 0.0, 15.0)) if len(i_fin) > 0 else 1.0

        t_fin = t_arr[np.isfinite(t_arr) & (t_arr > -30.0) & (t_arr < 90.0)]
        if len(t_fin) > 0:
            t_mean = float(np.mean(t_fin))
            m_t = 1.0
        else:
            t_mean = 0.0
            m_t = 0.0

        X_early[ci] = np.array(
            [
                cur_soh, d_soh, soh_drop, qc_norm, ce, e_norm,
                v_mean_n, v_std_n, vq10, vq50, vq90,
                i_chg_r, i_dch_r, t_dch_log, t_mean, m_t,
            ],
            dtype=np.float32,
        )
        QV_early[ci] = _extract_qv_curve(v, i, qd, q_init, v_lo, v_hi)

    cath = str(obj.get("cathode_material", "UNK")).upper()
    if "LFP" in cath or "FEPO4" in cath:
        chem_id = 0  # LFP
    elif "NCA" in cath or "AL" in cath:
        chem_id = 1  # NCA
    else:
        chem_id = 2  # NMC

    cp = obj.get("charge_protocol", [])
    dp = obj.get("discharge_protocol", [])
    proto_sig = json.dumps({"c": cp, "d": dp}, sort_keys=True, default=str) if cohort_idx == 0 else ""

    n_rpt_to_eol = int(np.sum(is_rpt[: eol_idx + 1]))
    rec = {
        "cell_name": stem,
        "cohort_id": cohort_idx,
        "chem_id": chem_id,
        "q_init": q_init,
        "eol_cycle": eol_exact,
        "eol_idx": eol_idx,
        "knee_cycle": knee_exact,
        "X_early": X_early,
        "QV_early": QV_early,
        "soh_to_eol": soh_to_eol,
        "proto_sig": proto_sig,
        "n_rpt_cycles": n_rpt_to_eol,
        "reb_raw": _rebound_diagnostics_curve(soh_raw_to_eol, k_start=50),
        "reb_filt": _rebound_diagnostics_curve(soh_to_eol, k_start=50),
    }
    return rec, "kept", flags


def _extract_replicate_group(cell_name: str, cohort_id: int, proto_sig: str = "") -> str:
    """Strictly label-blind replicate/protocol sibling group identifier across MATR, Tongji, and SNL."""
    if cohort_id == 0 and proto_sig:  # MATR: exact (charge_protocol, discharge_protocol) hash -> 77 unique groups
        h = hashlib.md5(proto_sig.encode("utf-8")).hexdigest()[:10]
        return f"MATR::{h}"
    if cohort_id == 3:  # SNL: SNL_18650_LFP_25C_0-100_0.5-3C_a/b/c/d -> strip trailing _a/_b/_c/_d
        parts = cell_name.rsplit("_", 1)
        if len(parts) == 2 and len(parts[1]) == 1 and parts[1].isalpha():
            return f"SNL::{parts[0]}"
    if cohort_id == 1:  # Tongji: Tongji1_CY25-025_1--1/3/4 -> group by protocol prefix before --
        if "--" in cell_name:
            return f"Tongji::{cell_name.split('--')[0]}"
    return f"C{cohort_id}::{cell_name}"


def _assign_label_blind_folds(cohort_ids: np.ndarray, n_folds: int = 5, seed: int = 42) -> np.ndarray:
    """Strictly LABEL-BLIND cohort-stratified random 5-fold CV (ZERO target label dependence -> exact CP exchangeability!)."""
    N = len(cohort_ids)
    fold_id = np.full(N, -1, dtype=np.int8)
    rng = np.random.default_rng(seed)
    for c_id in np.unique(cohort_ids):
        idx = np.where(cohort_ids == c_id)[0]
        perm = rng.permutation(idx)
        for rank, ci in enumerate(perm):
            fold_id[ci] = rank % n_folds
    assert np.all(fold_id >= 0)
    return fold_id


def _assign_label_blind_group_folds(
    cohort_ids: np.ndarray, cell_names: np.ndarray, n_folds: int = 5, seed: int = 42, proto_sigs: Optional[List[str]] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """Strictly LABEL-BLIND replicate/protocol-disjoint 5-fold GroupKFold across MATR, Tongji, and SNL!"""
    N = len(cohort_ids)
    sigs = proto_sigs if proto_sigs is not None else [""] * N
    groups = np.array([_extract_replicate_group(str(cn), int(ci), str(ps)) for cn, ci, ps in zip(cell_names, cohort_ids, sigs)])
    fold_id = np.full(N, -1, dtype=np.int8)
    rng = np.random.default_rng(seed)
    for c_id in np.unique(cohort_ids):
        c_mask = cohort_ids == c_id
        u_groups = np.unique(groups[c_mask])
        perm_g = rng.permutation(u_groups)
        g_sizes = [(g, int(np.sum(groups == g))) for g in perm_g]
        g_sizes.sort(key=lambda kv: kv[1], reverse=True)
        fold_loads = np.zeros(n_folds, dtype=np.int64)
        for g, sz in g_sizes:
            min_load = int(np.min(fold_loads))
            cands = np.where(fold_loads == min_load)[0]
            f_pick = int(rng.choice(cands))
            fold_id[groups == g] = f_pick
            fold_loads[f_pick] += sz
    assert np.all(fold_id >= 0)
    return fold_id, groups


def main() -> None:
    t0 = time.time()
    records: List[Dict] = []
    cohort_stats: Dict[str, Dict] = {}

    for c_idx, cname in enumerate(COHORTS):
        zp = RAW_BL_DIR / f"{cname}.zip"
        if not zp.is_file():
            raise FileNotFoundError(
                f"Missing public BatteryLife archive: {zp}\n"
                "Please download {MATR,Tongji,SDU,SNL}.zip from the official BatteryLife release "
                "and set BATTERY_RAW_ROOT to the directory containing them (see README.md)."
            )
        t_c0 = time.time()
        reason_counts = {
            "raw_total": 0,
            "kept": 0,
            "n_cyc_lt_120": 0,
            "bad_early_capacity": 0,
            "bad_q_init": 0,
            "bad_early_voltage": 0,
            "no_eol_reached": 0,
            "eol_lt_120": 0,
            "eol_lt120_soh50_gt82": 0,
        }
        with zipfile.ZipFile(zp) as zf:
            pkls = sorted([n for n in zf.namelist() if n.endswith(".pkl")])
            for pn in pkls:
                reason_counts["raw_total"] += 1
                obj = pickle.loads(zf.read(pn))
                rec, reason, flags = _parse_cell_pkl(obj, c_idx, Path(pn).stem)
                reason_counts[reason] = reason_counts.get(reason, 0) + 1
                reason_counts["eol_lt120_soh50_gt82"] += flags.get("eol_lt120_soh50_gt82", 0)
                if rec is not None:
                    records.append(rec)

        c_recs = [r for r in records if r["cohort_id"] == c_idx]
        eols_c = [r["eol_cycle"] for r in c_recs]
        knees_c = [r["knee_cycle"] for r in c_recs]
        rpt_cells = sum(1 for r in c_recs if r["n_rpt_cycles"] > 0)
        rpt_cycs = sum(r["n_rpt_cycles"] for r in c_recs)
        tot_cycs = sum(len(r["soh_to_eol"]) for r in c_recs)

        def _agg_reb(key: str) -> Dict[str, float]:
            return {
                "reb_gt05pp_pct": round(100.0 * float(np.mean([r[key]["reb_gt05pp"] for r in c_recs])), 2),
                "reb_gt15pp_pct": round(100.0 * float(np.mean([r[key]["reb_gt15pp"] for r in c_recs])), 2),
                "sust5_gt05pp_pct": round(100.0 * float(np.mean([r[key]["sust5_gt05pp"] for r in c_recs])), 2),
                "grid32_step_gt05pp_pct": round(100.0 * float(np.mean([r[key]["grid32_step_gt05pp"] for r in c_recs])), 2),
                "mono_floor_rmse_pp": round(float(np.mean([r[key]["mono_floor_pp"] for r in c_recs])), 4),
            }

        cohort_stats[cname] = {
            "raw_total": reason_counts["raw_total"],
            "kept_cells": reason_counts["kept"],
            "skipped_cells": reason_counts["raw_total"] - reason_counts["kept"],
            "attrition_breakdown": {
                "n_cyc_lt_120": reason_counts["n_cyc_lt_120"],
                "no_eol_reached": reason_counts["no_eol_reached"],
                "eol_lt_120": reason_counts["eol_lt_120"],
                "eol_lt120_soh50_gt82": reason_counts["eol_lt120_soh50_gt82"],
                "other_invalid": reason_counts["bad_early_capacity"] + reason_counts["bad_q_init"] + reason_counts["bad_early_voltage"],
            },
            "rpt_filtered_cells": rpt_cells,
            "rpt_filtered_cells_pct": round(100.0 * rpt_cells / max(len(c_recs), 1), 2),
            "rpt_filtered_cycles": rpt_cycs,
            "total_eol_cycles": tot_cycs,
            "rpt_filtered_cycles_pct": round(100.0 * rpt_cycs / max(tot_cycs, 1), 3),
            "rebound_raw": _agg_reb("reb_raw"),
            "rebound_rpt_filtered": _agg_reb("reb_filt"),
            "eol_min_med_max": [round(float(np.min(eols_c)), 1), round(float(np.median(eols_c)), 1), round(float(np.max(eols_c)), 1)],
            "knee_med": round(float(np.median(knees_c)), 1),
            "elapsed_s": round(time.time() - t_c0, 1),
        }
        print(
            f"[{cname:6s}] kept={reason_counts['kept']:3d}/{reason_counts['raw_total']:3d} "
            f"(no_eol={reason_counts['no_eol_reached']}, <120={reason_counts['n_cyc_lt_120']+reason_counts['eol_lt_120']}) | "
            f"RPT={rpt_cells} cells ({cohort_stats[cname]['rpt_filtered_cycles_pct']:.2f}% cycs) | "
            f"Reb>0.5pp raw->filt={cohort_stats[cname]['rebound_raw']['reb_gt05pp_pct']:.1f}%->{cohort_stats[cname]['rebound_rpt_filtered']['reb_gt05pp_pct']:.1f}% | "
            f"MonoFloor={cohort_stats[cname]['rebound_raw']['mono_floor_rmse_pp']:.3f}->{cohort_stats[cname]['rebound_rpt_filtered']['mono_floor_rmse_pp']:.3f}pp"
        )
        GLOBAL_HW_GUARD.check(f"ingest_{cname}")

    N = len(records)
    max_len = max(len(r["soh_to_eol"]) for r in records)
    X_early = np.stack([r["X_early"] for r in records], axis=0).astype(np.float32)
    QV_early = np.stack([r["QV_early"] for r in records], axis=0).astype(np.float32)
    SOH_full = np.full((N, max_len), np.nan, dtype=np.float32)
    for i, r in enumerate(records):
        L_i = len(r["soh_to_eol"])
        SOH_full[i, :L_i] = r["soh_to_eol"]

    cell_names = np.array([r["cell_name"] for r in records])
    cohort_id = np.array([r["cohort_id"] for r in records], dtype=np.int8)
    chem_id = np.array([r["chem_id"] for r in records], dtype=np.int8)
    q_init = np.array([r["q_init"] for r in records], dtype=np.float32)
    eol_cycle = np.array([r["eol_cycle"] for r in records], dtype=np.float32)
    eol_idx = np.array([r["eol_idx"] for r in records], dtype=np.int32)
    knee_cycle = np.array([r["knee_cycle"] for r in records], dtype=np.float32)
    proto_sigs = [r.get("proto_sig", "") for r in records]

    # Build 5 independent label-blind splits (seed 42 at index 0 for exact backward compatibility!)
    fold_id_multi = np.stack(
        [_assign_label_blind_folds(cohort_id, n_folds=N_OUTER_FOLDS, seed=s) for s in SPLIT_SEEDS_5],
        axis=0,
    ).astype(np.int8)
    fold_id = fold_id_multi[0].copy()

    g_splits = [
        _assign_label_blind_group_folds(cohort_id, cell_names, n_folds=N_OUTER_FOLDS, seed=s, proto_sigs=proto_sigs)
        for s in SPLIT_SEEDS_5
    ]
    fold_id_group_multi = np.stack([gs[0] for gs in g_splits], axis=0).astype(np.int8)
    fold_id_group = fold_id_group_multi[0].copy()
    replicate_group = g_splits[0][1]

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_npz = CACHE_DIR / "flowlife_cache.npz"
    np.savez_compressed(
        out_npz,
        X_early=X_early,
        QV_early=QV_early,
        SOH_full=SOH_full,
        cell_names=cell_names,
        cohort_id=cohort_id,
        chem_id=chem_id,
        q_init=q_init,
        eol_cycle=eol_cycle,
        eol_idx=eol_idx,
        knee_cycle=knee_cycle,
        fold_id=fold_id,
        fold_id_multi=fold_id_multi,
        fold_id_group=fold_id_group,
        fold_id_group_multi=fold_id_group_multi,
        replicate_group=replicate_group,
    )
    sz_mb = out_npz.stat().st_size / (1024 * 1024)

    overall_reb_raw = {
        k: round(float(np.mean([r["reb_raw"][k] for r in records])) * (100.0 if k != "mono_floor_pp" else 1.0), 4)
        for k in ("reb_gt05pp", "reb_gt15pp", "sust5_gt05pp", "grid32_step_gt05pp", "mono_floor_pp")
    }
    overall_reb_filt = {
        k: round(float(np.mean([r["reb_filt"][k] for r in records])) * (100.0 if k != "mono_floor_pp" else 1.0), 4)
        for k in ("reb_gt05pp", "reb_gt15pp", "sust5_gt05pp", "grid32_step_gt05pp", "mono_floor_pp")
    }
    raw_total_all = sum(cohort_stats[c]["raw_total"] for c in COHORTS)
    manifest = {
        "idea_id": "idea007",
        "version": "v2_rpt_filtered_multisplit",
        "model": "FlowLife-CP",
        "raw_total_cells": raw_total_all,
        "total_cells": N,
        "total_skipped_cells": raw_total_all - N,
        "n_unique_replicate_groups": int(len(np.unique(replicate_group))),
        "split_seeds_5": SPLIT_SEEDS_5,
        "cache_file": "data/cache_007/flowlife_cache.npz",
        "cache_size_mb": round(sz_mb, 2),
        "max_eol_len": int(max_len),
        "K_max": K_MAX,
        "qv_bins": QV_BINS,
        "n_outer_folds": N_OUTER_FOLDS,
        "overall_rebound_raw": overall_reb_raw,
        "overall_rebound_rpt_filtered": overall_reb_filt,
        "cohorts": cohort_stats,
        "elapsed_s": round(time.time() - t0, 1),
        "hw_telemetry": GLOBAL_HW_GUARD.summary_dict(),
    }
    mf_path = CACHE_DIR / "flowlife_manifest.json"
    mf_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"\n[DONE] Saved V2 {out_npz.name}: N={N}/{raw_total_all} cells, groups={manifest['n_unique_replicate_groups']}, size={sz_mb:.2f} MB, elapsed={manifest['elapsed_s']}s")


if __name__ == "__main__":
    main()
