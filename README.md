# Multi-Dimensional Redistribution of Global Marine Fishes Under Ocean Warming (1993–2024)

**Authors:** Dinh C. Pham and Han Q. Nguyen-Thi  
*Faculty of Information Systems, University of Information Technology, Vietnam National University Ho Chi Minh City*

An end-to-end, reproducible **Apache Spark** pipeline quantifying multidecadal (1993–2024) marine fish redistribution across **poleward latitude**, **depth**, and **3D realized thermal niche**, with explicit sampling-bias correction, validation on standardized trawl surveys and known-trend simulations, and thermal-buffering evaluation against fixed 3D warming baselines.

---

## Key Highlights

- **Global 3D Data Integration:** Processes `256.3M` cleaned OBIS records (`43.8M` quality-filtered marine fish records across 7 WoRMS classes), `38.4M` 3D Copernicus GREP monthly ocean temperature cells (`0–2,000 m`, derived from `13.06B` global ocean cells), and `2.83M` FISHGLOB v2.0.1 bottom-trawl records.
- **Bias-Correction Estimators:** Compares uncorrected baselines (**M0**), `0.25°` grid–year balancing (**M1**), and target-group inverse-effort weighting (**M2**) under frozen eligibility thresholds (`configuration/project.json`).
- **Validation (V1):** Under strong simulated sampling bias, M2 reduces latitudinal bias by `85%` and null depth false-positive rates from `100%` to `3.3%`; degraded FISHGLOB benchmarks identify structural coverage limits where reweighting alone cannot recover lost spatial extent.
- **Global 3D Redistribution & Thermal Buffering (E1–E2):** Moving from M0 to M2 reverses up to `10.4%` of trend signs and eliminates `18.4–32.5%` of uncorrected significant trends. After dataset-cluster bootstrap uncertainty quantification, realized thermal niche warming (`+0.21 °C/decade`, 95% CI `[+0.10, +0.34]`) is the sole robust global signal, with no net global thermal buffering (`47.5%` overshoot).
- **Robustness & Scalability (E3 & B1):** All `9/9` sensitivity variants preserve the ordering `M2 > M1 > M0`, and Apache Spark achieves `3.6×` speedup (`1 → 8` cores) with exact numerical agreement (`0.0` discrepancy) against DuckDB and pandas.

---

## Repository Structure

```text
.
├── configuration/
│   └── project.json                           # Frozen analytical parameters & dataset specifications
├── data/
│   ├── README.md                              # Primary data provenance + cleaned archive download guide
│   ├── metadata/                              # Dataset audits, GREP specs, and OBIS license registry
│   └── outputs/                               # Summary CSV/JSON tables and 300 DPI figures
├── paper/
│   ├── main.tex                               # IEEE Transactions manuscript source
│   ├── main.pdf                               # Compiled 8-page manuscript
│   ├── references.bib                         # Bibliography
│   └── figures/                               # Publication figures (300 DPI PNG)
├── scripts/
│   ├── 2_cleaning/                            # OBIS, FISHGLOB v2.0.1, and GREP ingestion & QA
│   ├── 3_dataPrep/                            # Marine fish subset, 0.25° grid regions, effort, 3D GREP mask
│   ├── 3_calcMetricOnBiasCorrectionMethods/   # Core M0/M1/M2 estimators, annual series, and unit tests
│   └── 4_experiments/                         # V1 validation, E1/E2 trends & bootstrap, E3 sensitivity, B1 benchmark, plots
├── requirements.txt
└── README.md
```

---

## Environment Setup

Tested on Linux / WSL 2 (Ubuntu 24.04 LTS) with **OpenJDK 21**, **Python 3.12**, and **PySpark 4.3.0** (processing timezone pinned to `UTC`):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Verify installation:
```bash
java -version
python --version
python -c "import pyspark; print(pyspark.__version__)"
```

---

## Data Acquisition

Because raw and intermediate scientific datasets exceed GitHub file limits, follow **[data/README.md](data/README.md)** to either:
1. Download and extract the pre-processed cleaned Parquet archive (~3.7 GB) into `data/`, or
2. Rebuild from scratch from OBIS (AWS Open Data S3), Copernicus Marine GREP, and FISHGLOB v2.0.1 (Zenodo).

---

## Reproducible Execution Pipeline

Run all commands from the repository root with `.venv` activated:

### Stage 1 — Raw Data Cleaning & Profiling (`scripts/2_cleaning/`)
*(Skip to Stage 3 if using the pre-processed cleaned archive from `data/README.md`.)*
```bash
python scripts/2_cleaning/d_1_obisCleaning.py
python scripts/2_cleaning/d_2_obisProfile.py
python scripts/2_cleaning/d_3_obisFishProfile.py
python scripts/2_cleaning/h_fishglob_clean.py
python scripts/2_cleaning/h_grep_prepare.py sync-yearly --delete-raw-after
```

### Stage 2 — Marine Fish Subset, Effort Surface & 3D GREP Mask (`scripts/3_dataPrep/`)
```bash
python scripts/3_dataPrep/d_obisFish.py
python scripts/3_dataPrep/d_gridRegions.py
python scripts/3_dataPrep/d_eligibleSpecies.py
python scripts/3_dataPrep/d_samplingEffortPerGrid.py
python scripts/3_dataPrep/h_grep_filter_obis_mask.py
```

### Stage 3 — M0/M1/M2 Annual Series & Unit Tests (`scripts/3_calcMetricOnBiasCorrectionMethods/`)
```bash
pytest -v scripts/3_calcMetricOnBiasCorrectionMethods/h_test_methods_core.py
python scripts/3_calcMetricOnBiasCorrectionMethods/d_lat.py
python scripts/3_calcMetricOnBiasCorrectionMethods/d_depth.py
python scripts/3_calcMetricOnBiasCorrectionMethods/d_temp.py
```

### Stage 4 — Validation, Global Trends, Sensitivity, Benchmarks & Figures (`scripts/4_experiments/`)
```bash
# V1: Controlled degradation on FISHGLOB v2.0.1 & known-trend simulations
python scripts/4_experiments/h_validation_v1_fishglob.py --n-bootstrap 100 --max-species-per-survey 10
python scripts/4_experiments/h_validation_v1_simulation.py --n-replicates 30 --n-bootstrap 100
python scripts/4_experiments/h_plot_v1_results.py

# E1 & E2: Multidimensional OLS/Theil-Sen trends, BH-FDR, thermal buffering, and dataset-cluster bootstrap
python scripts/4_experiments/d_e1e2_full_stats.py
python scripts/4_experiments/d_e1_e2_cluster_bootstrap.py

# E3: Coverage audits & 9 sensitivity variants (including within-event multiplicity)
python scripts/4_experiments/d_e3_event_multiplicity_check.py
python scripts/4_experiments/d_e3_coverage_sensitivity.py

# B1: Apache Spark scalability & cross-engine numerical verification (DuckDB / pandas)
python scripts/4_experiments/d_b1_sparkEfficiencyMeasure.py

# Publication figures (300 DPI)
python scripts/4_experiments/d_resultFig.py
```

---

## Citation

If you use this code or derived outputs, please cite:

```bibtex
@article{pham2026marine_redistribution,
  author  = {Pham, Dinh C. and Nguyen-Thi, Han Q.},
  title   = {Multi-Dimensional Redistribution of Global Marine Fishes Under Ocean Warming: A Bias-Corrected Multidecadal Analysis (1993--2024)},
  year    = {2026}
}
```
