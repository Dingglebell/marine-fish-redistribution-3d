# Multi-Dimensional Redistribution of Global Marine Fishes Under Ocean Warming: A Bias-Corrected Multidecadal Analysis

**Authors:**
- **Dinh Cong Pham** — University of Information Technology, VNU-HCM ([ORCID: 0009-0009-3247-8352](https://orcid.org/0009-0009-3247-8352))
- **Han Thi Quynh Nguyen** — University of Information Technology, VNU-HCM ([ORCID: 0009-0000-0042-8523](https://orcid.org/0009-0000-0042-8523))
- **Tri Nguyen Ho Duy** — University of Information Technology, VNU-HCM ([ORCID: 0000-0003-0643-1525](https://orcid.org/0000-0003-0643-1525))
- **Tri Nguyen** — University of Information Technology, VNU-HCM ([ORCID: 0000-0002-5220-1862](https://orcid.org/0000-0002-5220-1862))

An end-to-end, reproducible, out-of-core **Apache Spark** pipeline quantifying multidecadal (1993–2024) marine fish redistribution across **poleward latitude**, **depth**, and **3D realized thermal niche**, with explicit sampling-bias correction, validation on standardized bottom-trawl surveys and known-trend simulations, and thermal-buffering evaluation against fixed 3D warming baselines.

---

## Key Highlights

- **Global 3D Data Integration:** Processes `256.3M` cleaned OBIS records (`43.8M` quality-filtered marine fish records across 7 WoRMS classes), `38.4M` 3D Copernicus GREP monthly ocean temperature cells (`0–2,000 m`, masked from `13.06B` global ocean cells), and `2.83M` FISHGLOB v2.0.1 bottom-trawl records.
- **Bias-Correction Estimators:** Compares uncorrected baselines (**M0**), `0.25°` grid–year balancing (**M1**), and target-group inverse-effort weighting (**M2**) under frozen eligibility thresholds (`configuration/project.json`).
- **Validation (V1):** Under strong simulated sampling bias, M2 reduces latitudinal bias by `85%` and null depth false-positive rates from `100%` to `3.3%` (while strong-bias latitudinal CI coverage remains sub-nominal), and degraded FISHGLOB trawl benchmarks demonstrate that effort weighting cannot overcome severe structural coverage loss.
- **Global 3D Redistribution & Thermal Buffering (E1–E2):** Moving from M0 to M2 reverses up to `10.3%` of trend signs and removes BH-FDR significance from `18.4–32.5%` of M0-significant series. Once dataset-cluster uncertainty is accounted for, realized thermal niche warming (`+0.21 °C/decade`; 95% CI `[+0.10, +0.34]`) is the sole robust global signal, whereas global poleward shifts split nearly 50/50 across species. Observed shifts yield no net global thermal buffering (`47.5%` overshoot), with species-level medians diverging between Northern/Polar buffering and Southern acceleration while hemispheric dataset-cluster CIs span zero amid Northern Temperate data skew (`74.7%`).
- **Robustness & Scalability (E3 & B1):** All `9/9` sensitivity variants—including event-level deduplication—consistently shift global latitude medians poleward (`M2 > M1 > M0`), and Apache Spark achieves `3.6×` core scaling (`1 → 8` cores) with agreement within floating-point tolerance (`max |diff| ≤ 2.83 × 10⁻¹⁰`) against DuckDB and pandas.

---

## Repository Structure

```text
.
├── configuration/
│   └── project.json                           # Frozen analytical parameters & dataset specifications
├── data/
│   ├── README.md                              # Primary data provenance + cleaned archive download guide
│   ├── metadata/                              # Dataset audits, GREP specs, and OBIS license registry
│   └── outputs/                               # Summary CSV/JSON tables and 300 DPI PNG figures
├── paper/
│   ├── main.tex                               # IEEE Transactions manuscript source
│   ├── main.pdf                               # Compiled 8-page manuscript
│   ├── references.bib                         # Bibliography (19 entries)
│   └── figures/                               # Vector PDF and 300 DPI PNG publication figures (7 figures)
├── scripts/
│   ├── 2_cleaning/                            # OBIS, FISHGLOB v2.0.1, and GREP ingestion & QA
│   ├── 3_dataPrep/                            # Marine fish subset, 0.25° grid regions, effort, 3D GREP mask
│   ├── 3_calcMetricOnBiasCorrectionMethods/   # Core M0/M1/M2 estimators, annual series, and unit tests
│   └── 4_experiments/                         # V1 validation, E1/E2 trends & bootstrap, E3 sensitivity, B1 benchmark, plots
├── CITATION.cff
├── LICENSE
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
2. Rebuild from scratch from OBIS (AWS Open Data S3), Copernicus Marine GREP (`GLOBAL_MULTIYEAR_PHY_ENS_001_031`), and FISHGLOB v2.0.1 (Zenodo `10218308`).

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

# Publication figures (vector PDF + 300 DPI PNG)
python scripts/4_experiments/d_fig0_framework.py
python scripts/4_experiments/d_resultFig.py
```

---

## Acknowledgement

This research was supported by The VNUHCM-University of Information Technology's Scientific Research Support Fund.

## Citation

If you use this code or derived outputs, please cite using `CITATION.cff` or the following BibTeX entry:

```bibtex
@article{pham2026marine_redistribution,
  author  = {Pham, Dinh Cong and Nguyen, Han Thi Quynh and Nguyen Ho Duy, Tri and Nguyen, Tri},
  title   = {Multi-Dimensional Redistribution of Global Marine Fishes Under Ocean Warming: A Bias-Corrected Multidecadal Analysis (1993--2024)},
  year    = {2026},
  url     = {https://github.com/Dingglebell/marine-fish-redistribution-3d}
}
```

## License

Code in this repository is released under the [MIT License](LICENSE). Underlying open datasets retain their respective upstream licenses (see [data/README.md](data/README.md) and `data/metadata/obis_licenses.tsv`).
