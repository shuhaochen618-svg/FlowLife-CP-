# FlowLife-CP

**FlowLife-CP: Dual-Axis Functional Flow Matching with Exact Localized Conformal Tubes for Early-Life Lithium-Ion Battery Trajectory Forecasting**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-brightgreen.svg)]()

A 100% purely data-driven (**zero physics / ECM / electrochemical equations**) generative trajectory forecasting and distribution-free uncertainty quantification toolkit for laboratory early-cycle screening, qualification testing, and protocol triage across multi-chemistry lithium-ion battery cohorts (`MATR`, `Tongji`, `SDU`, `SNL`; 370 eligible cells spanning 120–3,573 cycles, a 29.8× lifetime range).

## Key Components

- **Dual-Axis Generative Decomposition & Exact Dirichlet Pinning**: Factorizes remaining battery degradation after any causal early observation cutoff $K \in [30, 100]$ into log remaining useful life ($\log \mathrm{RUL}$) and an analytically right-pinned normalized-life shape function $g(s) \in [0, 1]$ ($s \in (0, 1]$, $g(1) = 0$ exact, `BDerr = 0.000 pp`), eliminating fixed-grid padding artifacts across heterogeneous cell lifespans without imposing brittle hard-monotone CLR simplex constraints.
- **Function-Space Optimal-Transport Flow Matching**: Combines a variance-matched $C^1$ Pinned Matérn-3/2 Gaussian Process prior (`52.07×` lower discrete Dirichlet energy than white noise), a discrete Sobolev-$H^1$ velocity loss controlling supremum trajectory error (Theorem 1), Logit-Normal flow-time sampling, and full second-order Heun ODE integration (`0.220–0.608 ms/cell` across 4–12 steps; `4.7×–13.1×` faster than 100-step `v`-prediction DDIM).
- **Exact Localized Functional Conformal Tubes (Stage 2)**: Implements the exact finite-sample localized conformal quantile solver of Guan (2023, *Biometrika*) with a strictly symmetric adaptive $k$-NN local kernel and explicit fail-closed $+\infty$ abstention on isolated out-of-distribution protocols, lifting hard-minority `SNL` simultaneous 90% coverage by `+16.71 pp` (Exchangeable $K=100$) and `+17.39 pp` (GroupKFold $K=100$).
- **Symmetric 10-Model Benchmark & 9-Test Permanent Verification Suite**: Evaluates 10 fairly matched models (including exact `318,801`-parameter parity across all four generative architectures and unified analytical pinning across all dual-axis comparators) under 5-split Exchangeable CV, 5-split Replicate/Protocol-Disjoint GroupKFold, unified 5-seed 9-variant ablations (including zero-retrain Post-Hoc Isotonic PAVA), complete 4-laboratory Leave-One-Laboratory-Out (LOLO) transfer, and 3-seed early-telemetry XAI.

## Verified Headline Performance (5 Independent Splits/Seeds)

Aggregate verified JSON outputs are bundled in [`verified_results/`](verified_results/) for immediate inspection:

| Regime | Cutoff | Shape RMSE (pp) ↓ | F-CRPS (pp) ↓ | RUL MAE (cyc) ↓ | Knee MAE (cyc) ↓ | Simultaneous 90% Coverage | Loc-MPIW90 (pp) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Exchangeable 5-Fold CV | `K = 100` | **0.4968** | **0.3057** | **82.9** | **82.7** | **89.8%** | **3.78** |
| Exchangeable 5-Fold CV | `K = 50` | **0.5837** | **0.3629** | 89.6 | **88.4** | **90.8%** | **4.28** |
| Replicate-Disjoint GroupKFold | `K = 100` | **0.6212** | **0.3866** | 124.9 | 111.1 | **90.5%** | **4.50** |
| Replicate-Disjoint GroupKFold | `K = 50` | **0.7673** | **0.4889** | 136.2 | 122.0 | **89.3%** | **5.12** |

## Installation & Quickstart (< 10 s, No Raw Data Required)

```bash
pip install -r requirements.txt
python verify_quickstart.py
```

Execute the 9-test mathematical, causality, and anti-leakage verification suite (cache-dependent split assertions automatically activate once `step1_build_flowlife_cache.py` has been run):

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

## Full Reproduction on Public BatteryLife Archives

1. Download the four public standardized `BatteryLife` raw archives (`MATR.zip`, `Tongji.zip`, `SDU.zip`, `SNL.zip`) from their original archival releases:
   - **MATR**: Severson et al. (*Nat. Energy*, 2019) & Attia et al. (*Nature*, 2020)
   - **Tongji**: Zhu et al. (*Nat. Commun.*, 2022)
   - **SNL**: Preger et al. (*J. Electrochem. Soc.*, 2020)
   - **SDU & Standardized Archives**: Tan et al. (`BatteryLife`, *KDD*, 2025)
2. Point `BATTERY_RAW_ROOT` to the folder containing `{MATR,Tongji,SDU,SNL}.zip` (or a parent folder containing `01_BatteryLife/raw/`):

```bash
export BATTERY_RAW_ROOT="/path/to/01_BatteryLife/raw"
# On Windows PowerShell:
# $env:BATTERY_RAW_ROOT = "path\to\01_BatteryLife\raw"
```

3. Run the complete end-to-end reproduction pipeline:

```bash
# Step 1: Build causal RPT-filtered 4-cohort cache (< 20 MB) and 5x5 splits
python step1_build_flowlife_cache.py

# Step 2: Run full 9/9 permanent unit & cache-integrity gate tests
python -m unittest discover -s tests -p "test_*.py" -v

# Step 3: Run 5-seed Exchangeable + Replicate-Disjoint GroupKFold 10-model benchmarks
python step5_run_paper_main_5seed.py

# Step 4: Run unified 5-seed ablations, ODE vs. v-pred DDIM Pareto, 4-Lab LOLO & 3-seed XAI
python step6_run_paper_ablations_and_crosslab.py

# Step 5: Generate publication vector figures (Fig. 2-8 + Graphical Abstract) & LaTeX tables
python step7_make_paper_figures.py
python step8_make_graphical_abstract_007.py
python step_export_macros_007.py --out-dir outputs/paper_macros
```

## Repository Structure

```text
FlowLife-CP/
├── src/
│   ├── flowlife_config.py                     # Path registry (BATTERY_RAW_ROOT) & locked constants
│   ├── flowlife_models.py                     # FlowLife-CP, C^1 Pinned GP, Sobolev-H1, Heun ODE & 9 baselines
│   ├── functional_cp.py                       # Exact Guan (2023) localized conformal calibrator & knee tools
│   └── hw_guard.py                            # Automatic RAM/VRAM hardware safety guard
├── tests/
│   └── test_flowlife_gate.py                  # 9-test causality, math, conformal & anti-leakage gate suite
├── verified_results/                          # Published RFC 8259 aggregate benchmark & manifest JSONs (<0.6 MB)
├── step1_build_flowlife_cache.py              # Streaming cache builder with causal operating-current RPT filter
├── step5_run_paper_main_5seed.py              # 5-seed Exchangeable & GroupKFold 10-model benchmark runner
├── step6_run_paper_ablations_and_crosslab.py  # 5-seed ablations, ODE Pareto, 4-Lab LOLO & 3-seed XAI runner
├── step7_make_paper_figures.py                # Publication vector figure generator (Fig. 2-8, editable SVG/PDF/PNG)
├── step8_make_graphical_abstract_007.py       # 3-panel Graphical Abstract generator
├── step_export_macros_007.py                  # Deterministic LaTeX macro & Tables 1-4 exporter
├── verify_quickstart.py                       # <10 s zero-data smoke & mathematical parity verifier
├── requirements.txt                           # Minimal reproducible Python dependencies
├── .gitignore
└── LICENSE                                    # MIT License
```

## Citation

```bibtex
@article{chen2026flowlifecp,
  title   = {FlowLife-CP: Dual-Axis Functional Flow Matching with Exact Localized Conformal Tubes for Early-Life Lithium-Ion Battery Trajectory Forecasting},
  author  = {Chen, Shuhao and Han, Feng and Zheng, Hao and Huang, Yiwen and Tu, Chengyi},
  journal = {Journal of Energy Storage},
  year    = {2026},
  note    = {Submitted manuscript}
}
```

## License

Released under the [MIT License](LICENSE).
