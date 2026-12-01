"""Path Registry & Locked Constants for FlowLife-CP (Open-Source Release).

100% Pure Data-Driven Early-Life Lithium-Ion Battery Trajectory Forecasting with
Dual-Axis Functional Flow Matching and Exact Localized Conformal Tubes.
Zero local machine paths: configure raw BatteryLife archives via `BATTERY_RAW_ROOT`.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = REPO_ROOT
DATA_DIR = REPO_ROOT / "data"
CACHE_DIR = Path(os.environ.get("FLOWLIFE_CACHE_DIR", "").strip() or (DATA_DIR / "cache_007"))
RESULTS_DIR = Path(os.environ.get("FLOWLIFE_RESULTS_DIR", "").strip() or (DATA_DIR / "results_007"))
FIGURES_DIR = REPO_ROOT / "figures"


def _resolve_raw_bl_dir() -> Path:
    """Resolve the public BatteryLife raw archive directory lazily via BATTERY_RAW_ROOT.

    Supports pointing `BATTERY_RAW_ROOT` either directly to the directory containing
    `{MATR,Tongji,SDU,SNL}.zip` (e.g. `.../01_BatteryLife/raw`) or to a parent root
    containing `01_BatteryLife/raw/`.
    """
    env_p = os.environ.get("BATTERY_RAW_ROOT", "").strip()
    if env_p:
        p = Path(env_p).expanduser()
        if (p / "MATR.zip").is_file():
            return p
        if (p / "01_BatteryLife" / "raw").is_dir():
            return p / "01_BatteryLife" / "raw"
        return p
    return DATA_DIR / "raw"


RAW_BL_DIR = _resolve_raw_bl_dir()

# 4 multi-chemistry, multi-laboratory cohorts (370 eligible cells, 29.8x lifetime span)
COHORTS = ["MATR", "Tongji", "SDU", "SNL"]

# Variable-length early observation & functional trajectory constants
K_MAX = 100
K_TRAIN_MIN = 30
K_TRAIN_MAX = 100
K_EVAL_LIST = [50, 100]
K_LGBM_TRAIN_GRID = [30, 40, 50, 60, 70, 80, 90, 100]

SHAPE_M = 32  # 32-point normalized remaining-life progress grid s in (0, 1]
QV_BINS = 32  # 32-point normalized discharge curve grid v_norm in [0.05, 0.95]
EOL_THRESH = 0.80
MIN_EOL_CYCLES = 120
MIN_SOH_AT_K = 0.82
MIN_RUL_REMAINING = 20

N_OUTER_FOLDS = 5
PHASE0_SEEDS = [42, 2024, 3407]
CONFORMAL_ALPHA = 0.10  # Nominal 90% simultaneous functional conformal tube
