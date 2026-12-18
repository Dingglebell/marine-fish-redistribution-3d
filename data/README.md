# Data Availability & Reproduction Guide

Large binary datasets (`.parquet`, `.nc`, `.zip`) are excluded from Git version control. All derived summary tables (`data/outputs/*.csv`, `data/outputs/*.json`) and publication figures (`data/outputs/figures/*.png`) are included directly in this repository so every figure and summary statistic can be inspected immediately.

To re-run the full Apache Spark pipeline, you can either **download the pre-processed cleaned datasets (~3.7 GB)** (Option A, fastest) or **rebuild everything from the primary public archives** (Option B).

---

## Option A — Fast-Track: Pre-Processed Clean Data Archive (~3.7 GB)

Download the compressed clean dataset archive containing all intermediate Parquet tables required to run Stages 3–4 (metric estimation, validation V1, global 3D trends E1/E2, sensitivity E3, and Spark benchmark B1):

- **Google Drive folder (`marine-fish-redistribution-3d-clean-data`):** https://drive.google.com/drive/folders/1GcHRYJI34d4tCxwYwu_OpsdHceFXiqor?usp=sharing
- **Archive filename:** `marine_range_shifts_clean_data.zip`
- **SHA-256 checksum:** `90e1ef3bbf425f99828ab656774b72e696e1bb607f52b961a136eb617ec08d81`

### Archive Contents & Target Paths

Extract directly into the repository root so that the directory tree matches:

```text
data/
├── clean/
│   ├── obis_fish/                     # ~2.98 GB | 43,843,126 cleaned marine fish records (7 WoRMS classes, 1993-2024)
│   ├── obis_fish_temp.parquet/        # ~290 MB  | 3D OBIS records matched to GREP potential temperatures
│   ├── grep_obis_3d/                  # ~327 MB  | 38,417,280 GREP monthly 3D ocean temperature rows (1993-2024, 0-2000 m)
│   ├── fishglob/
│   │   ├── hauls.parquet/             # Standardized FISHGLOB v2.0.1 trawl hauls (true absences + effort)
│   │   └── catch.parquet/             # Standardized FISHGLOB v2.0.1 species catch records
│   ├── effort_grid_year.parquet/      # ~2.2 MB  | Target-group sampling effort per 0.25-deg cell x year
│   ├── eligible_species.parquet/      # ~0.2 MB  | Frozen eligibility flags (3,607 lat / 2,070 depth / 2,045 3D species)
│   └── grid_regions.parquet/          # ~0.2 MB  | 61,318 0.25-deg ocean cells mapped to hemispheres & latitudinal zones
└── outputs/
    ├── nd3_annual_lat.parquet/        # ~4.3 MB  | Annual M0/M1/M2 poleward latitude series
    ├── nd3_annual_depth.parquet/      # ~2.3 MB  | Annual M0/M1/M2 depth series
    ├── nd3_annual_temp.parquet/       # ~2.3 MB  | Annual M0/M1/M2 realized thermal niche series
    └── nd3_annual_fixed_baseline_temp.parquet/  # ~1.0 MB | Fixed 5-year 3D baseline warming reference (RQ3)
```

Extraction command (from the repository root):
```bash
# Optional integrity check (expected: 90e1ef3bbf425f99828ab656774b72e696e1bb607f52b961a136eb617ec08d81)
sha256sum marine_range_shifts_clean_data.zip

unzip -q marine_range_shifts_clean_data.zip -d .
```

---

## Option B — Full Reproduction from Primary Public Archives

| Source | Official Access & Version | Role | Local Raw Directory |
|---|---|---|---|
| **OBIS** | AWS Open Data S3: `s3://obis-open-data/occurrence/` (licenses: `s3://obis-open-data/licenses.tsv`, preserved in `data/metadata/obis_licenses.tsv`) | Global marine presence-only occurrences (`7,493` Parquet files, ~93 GiB raw → `256.26M` cleaned 1993–2024 rows) | `data/raw/obis/` |
| **GREP (CMEMS)** | Copernicus Marine Service product `GLOBAL_MULTIYEAR_PHY_ENS_001_031`, dataset `cmems_mod_glo_phy-mnstd_my_0.25deg_P1M-m` (`thetao_mean`, `thetao_std`, 1993–2024, 0–2,000 m, 54 NEMO depth levels) | Monthly 3D ocean potential temperature on 0.25° grid (`0.00/0.25/0.50/0.75` centers) | `data/raw/grep/` |
| **FISHGLOB** | Zenodo record `10218308`, version **v2.0.1** (`doi:10.5281/zenodo.10218308`, ZIP MD5: `f5810be6ff573cb955fff75a3d6ff76d`) | Standardized bottom-trawl survey benchmark for controlled bias validation (V1) | `data/raw/fishglob/` |

1. Download OBIS occurrence Parquet files via AWS CLI (`aws s3 sync --no-sign-request s3://obis-open-data/occurrence/ data/raw/obis/`).
2. Download `FishGlob_data-v2.0.1.zip` from Zenodo (`10218308`) into `data/raw/fishglob/` and verify MD5 `f5810be6ff573cb955fff75a3d6ff76d`.
3. Configure Copernicus Marine credentials (`copernicusmarine login`) and run Stage 1–2 scripts in the main [README.md](../README.md).

---

## Provenance, Metadata & Attribution

- Full dataset audits, grid specifications, and source manifests are stored in `data/metadata/`.
- **OBIS attribution:** Individual OBIS datasets carry distinct Creative Commons licenses (`CC0`, `CC-BY`, `CC-BY-NC`); the complete dataset-level license registry is retained in `data/metadata/obis_licenses.tsv`.
- **GREP attribution:** Generated using E.U. Copernicus Marine Service Information (`GLOBAL_MULTIYEAR_PHY_ENS_001_031`).
- **FISHGLOB attribution:** Maureaud et al., FISHGLOB_data v2.0.1 (`doi:10.5281/zenodo.10218308`).
