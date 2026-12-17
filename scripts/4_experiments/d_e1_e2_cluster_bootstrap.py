"""Cluster Bootstrap 95% CI theo dataset_id cho E1 (3 chieu) & E2 (RQ3).

Cach lam 2 buoc don gian & chinh xac:
1. Spark SQL gom gon 43,8M dong obis_fish & 14,95M dong obis_fish_temp theo
   (species_id, hemisphere, year, dataset_id) thanh 3 bang nho.
2. NumPy lap B = 200 lan boc ngau nhien co hoan lai toan bo cac dataset_id (ca bo du lieu
   di cung nhau) de tinh khoang tin cay 95% [p2.5, p97.5] cho M0, M2 va hieu RQ3 (NH/SH).
"""

import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
from pyspark.sql import SparkSession

ROOT = Path(__file__).resolve().parents[2]
CLEAN = ROOT / "data/clean"
OUT = ROOT / "data/outputs"
TMP_DIR = OUT / "_tmp_cluster_boot"

N_BOOT = 200
SEED = 2026
KM_PER_DEG = 111.1

t0 = time.perf_counter()

# ==============================================================================
# PHAN 1: SPARK SQL - GOM GON DU LIEU THEO (species_id, hemisphere, year, dataset_id)
# ==============================================================================
spark = (
    SparkSession.builder
    .appName("MRS_Cluster_Bootstrap_Prep")
    .master("local[4]")
    .config("spark.driver.memory", "12g")
    .config("spark.sql.session.timeZone", "UTC")
    .getOrCreate()
)

obisFish = spark.read.option("pathGlobFilter", "*.parquet").parquet(str(CLEAN / "obis_fish"))
obisFish.createOrReplaceTempView("obisFish")

eligibleSp = spark.read.option("pathGlobFilter", "*.parquet").parquet(str(CLEAN / "eligible_species.parquet"))
eligibleSp.createOrReplaceTempView("eligibleSp")

grid = spark.read.option("pathGlobFilter", "*.parquet").parquet(str(CLEAN / "grid_regions.parquet"))
grid.createOrReplaceTempView("grid")

effort = spark.read.option("pathGlobFilter", "*.parquet").parquet(str(CLEAN / "effort_grid_year.parquet"))
effort.createOrReplaceTempView("effort")

fishTemp = spark.read.option("pathGlobFilter", "*.parquet").parquet(str(CLEAN / "obis_fish_temp.parquet"))
fishTemp.createOrReplaceTempView("fishTemp")

print("[1/4] Spark SQL dang gom 3 bang theo dataset_id...")

# 1a. Vi do theo dataset_id
lat_ds = spark.sql("""
    SELECT
        species_id, hemisphere, year, dataset_id,
        COUNT(*) AS cnt_m0,
        SUM(ABS(lat)) AS sum_m0,
        SUM(1.0 / effort_events) AS w_m2,
        SUM((1.0 / effort_events) * ABS(lat)) AS sum_m2
    FROM obisFish
    JOIN eligibleSp USING (species_id)
    JOIN grid USING (grid_lat, grid_lon)
    JOIN effort USING (grid_lat, grid_lon, year)
    WHERE eligible_lat = true
      AND dataset_id IS NOT NULL
    GROUP BY species_id, hemisphere, year, dataset_id
""")
lat_ds.coalesce(1).write.mode("overwrite").parquet(str(TMP_DIR / "lat_ds.parquet"))

# 1b. Do sau (mean) theo dataset_id
depth_ds = spark.sql("""
    SELECT
        species_id, hemisphere, year, dataset_id,
        COUNT(*) AS cnt_m0,
        SUM(depth_m) AS sum_m0,
        SUM(1.0 / effort_events_depth) AS w_m2,
        SUM((1.0 / effort_events_depth) * depth_m) AS sum_m2
    FROM obisFish
    JOIN eligibleSp USING (species_id)
    JOIN grid USING (grid_lat, grid_lon)
    JOIN effort USING (grid_lat, grid_lon, year)
    WHERE eligible_depth = true
      AND depth_clean_ok = true
      AND effort_events_depth > 0
      AND dataset_id IS NOT NULL
    GROUP BY species_id, hemisphere, year, dataset_id
""")
depth_ds.coalesce(1).write.mode("overwrite").parquet(str(TMP_DIR / "depth_ds.parquet"))

# 1c. Nhiet do GREP theo dataset_id
temp_ds = spark.sql("""
    SELECT
        species_id, hemisphere, year, dataset_id,
        COUNT(*) AS cnt_m0,
        SUM(thetao_mean) AS sum_m0,
        SUM(1.0 / effort_events_depth) AS w_m2,
        SUM((1.0 / effort_events_depth) * thetao_mean) AS sum_m2
    FROM fishTemp
    WHERE thetao_mean IS NOT NULL
      AND dataset_id IS NOT NULL
    GROUP BY species_id, hemisphere, year, dataset_id
""")
temp_ds.coalesce(1).write.mode("overwrite").parquet(str(TMP_DIR / "temp_ds.parquet"))

spark.stop()
print(f"      Xong phan Spark sau {time.perf_counter() - t0:.1f} giay.")


# ==============================================================================
# PHAN 2: CLUSTER BOOTSTRAP THEO dataset_id (B = 200 LAN LAP)
# ==============================================================================
def read_pq(folder: Path) -> pd.DataFrame:
    files = sorted(p for p in folder.rglob("*.parquet") if not p.name.startswith("."))
    return pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)


def ols_slopes_by_series(
    sp_idx: np.ndarray,
    x_centered: np.ndarray,
    y_vals: np.ndarray,
    valid_mask: np.ndarray,
    is_early: np.ndarray,
    is_late: np.ndarray,
    n_series: int,
    scale: float,
) -> np.ndarray:
    """Tinh nhanh do doc OLS (/thap ky) cho tat ca chuoi (species, hemisphere) cung luc."""
    m = valid_mask & np.isfinite(y_vals)
    sp = sp_idx[m]
    x = x_centered[m]
    y = y_vals[m]

    n = np.bincount(sp, minlength=n_series).astype(np.float64)
    n_e = np.bincount(sp, weights=is_early[m], minlength=n_series)
    n_l = np.bincount(sp, weights=is_late[m], minlength=n_series)
    sx = np.bincount(sp, weights=x, minlength=n_series)
    sy = np.bincount(sp, weights=y, minlength=n_series)
    sxx = np.bincount(sp, weights=x * x, minlength=n_series)
    sxy = np.bincount(sp, weights=x * y, minlength=n_series)

    denom = n * sxx - sx * sx
    ok = (n >= 15) & (n_e >= 5) & (n_l >= 5) & (denom > 0)
    slopes = np.full(n_series, np.nan, dtype=np.float64)
    slopes[ok] = ((n[ok] * sxy[ok] - sx[ok] * sy[ok]) / denom[ok]) * 10.0 * scale
    return slopes


def run_cluster_bootstrap(
    ds_df: pd.DataFrame,
    valid_csv: Path,
    scale: float,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, int]:
    """Boc ngau nhien co hoan lai toan bo dataset_id va tinh lai do doc M0, M2."""
    valid_df = pd.read_csv(valid_csv)[["species_id", "hemisphere"]].drop_duplicates().reset_index(drop=True)
    valid_df["sp_idx"] = np.arange(len(valid_df), dtype=np.int32)
    n_series = len(valid_df)

    df = ds_df.merge(valid_df, on=["species_id", "hemisphere"], how="inner")
    n_datasets = int(df["dataset_id"].nunique())

    # Ma hoa dataset_id va (sp_idx, year) thanh so nguyen de dung np.bincount sieu nhanh
    ds_codes, _ = pd.factorize(df["dataset_id"], sort=True)
    sy_keys = df[["sp_idx", "year"]].drop_duplicates().sort_values(["sp_idx", "year"]).reset_index(drop=True)
    sy_keys["sy_idx"] = np.arange(len(sy_keys), dtype=np.int32)
    n_sy = len(sy_keys)

    df = df.merge(sy_keys, on=["sp_idx", "year"], how="inner")
    sy_idx = df["sy_idx"].to_numpy(dtype=np.int32)
    cnt_m0 = df["cnt_m0"].to_numpy(dtype=np.float64)
    sum_m0 = df["sum_m0"].to_numpy(dtype=np.float64)
    w_m2 = df["w_m2"].to_numpy(dtype=np.float64)
    sum_m2 = df["sum_m2"].to_numpy(dtype=np.float64)

    sy_sp = sy_keys["sp_idx"].to_numpy(dtype=np.int32)
    sy_yr = sy_keys["year"].to_numpy(dtype=np.float64)
    sy_x = sy_yr - 2008.0
    sy_early = (sy_yr <= 2008).astype(np.float64)
    sy_late = (sy_yr >= 2009).astype(np.float64)

    # Tinh ma tran (n_boot, n_series) cho M0 va M2
    boot_m0 = np.empty((n_boot, n_series), dtype=np.float64)
    boot_m2 = np.empty((n_boot, n_series), dtype=np.float64)
    rng = np.random.default_rng(seed)

    for b in range(n_boot):
        # Moi dataset_id duoc boc k lan (0, 1, 2...); tong so luot = n_datasets
        mult = rng.multinomial(n_datasets, np.full(n_datasets, 1.0 / n_datasets))
        row_mult = mult[ds_codes].astype(np.float64)

        tot_c0 = np.bincount(sy_idx, weights=row_mult * cnt_m0, minlength=n_sy)
        tot_s0 = np.bincount(sy_idx, weights=row_mult * sum_m0, minlength=n_sy)
        y0 = np.divide(tot_s0, tot_c0, out=np.full(n_sy, np.nan), where=tot_c0 > 0)
        boot_m0[b] = ols_slopes_by_series(sy_sp, sy_x, y0, tot_c0 > 0, sy_early, sy_late, n_series, scale)

        tot_w2 = np.bincount(sy_idx, weights=row_mult * w_m2, minlength=n_sy)
        tot_s2 = np.bincount(sy_idx, weights=row_mult * sum_m2, minlength=n_sy)
        y2 = np.divide(tot_s2, tot_w2, out=np.full(n_sy, np.nan), where=tot_w2 > 0)
        boot_m2[b] = ols_slopes_by_series(sy_sp, sy_x, y2, tot_w2 > 0, sy_early, sy_late, n_series, scale)

    return valid_df, boot_m0, boot_m2, n_datasets


def summarize_boot(
    label: str,
    unit: str,
    method: str,
    point_est: float,
    boot_mat: np.ndarray,
    n_datasets: int,
    mask_cols: np.ndarray | None = None,
) -> dict[str, object]:
    sub = boot_mat if mask_cols is None else boot_mat[:, mask_cols]
    meds = np.nanmedian(sub, axis=1)
    # Ty le (%) chuoi co 95% CI khong chua so 0 (xu huong vung theo cum dataset)
    ci_lo_sp = np.nanpercentile(sub, 2.5, axis=0)
    ci_hi_sp = np.nanpercentile(sub, 97.5, axis=0)
    pct_ci_excl0 = float(np.mean((ci_lo_sp > 0) | (ci_hi_sp < 0)) * 100.0)
    return {
        "metric": label,
        "unit": unit,
        "method": method,
        "n_series": int(sub.shape[1]),
        "n_datasets": n_datasets,
        "n_bootstrap": int(sub.shape[0]),
        "point_median": round(float(point_est), 4),
        "boot_median": round(float(np.median(meds)), 4),
        "cluster_ci95_low": round(float(np.percentile(meds, 2.5)), 4),
        "cluster_ci95_high": round(float(np.percentile(meds, 97.5)), 4),
        "pct_series_ci95_excludes_zero": round(pct_ci_excl0, 2),
    }


summary_rows = []

# 2a. Vi do
print("[2/4] Dang chay Cluster Bootstrap (200 lan) cho Vi do...")
lat_full = pd.read_csv(OUT / "e1_lat_full_stats.csv")
_, lat_b0, lat_b2, n_ds_lat = run_cluster_bootstrap(read_pq(TMP_DIR / "lat_ds.parquet"), OUT / "e1_lat_full_stats.csv", KM_PER_DEG, N_BOOT, SEED)
summary_rows.append(summarize_boot("Latitude", "km/decade", "M0", float(lat_full["ols_m0"].median()), lat_b0, n_ds_lat))
summary_rows.append(summarize_boot("Latitude", "km/decade", "M2", float(lat_full["ols_m2"].median()), lat_b2, n_ds_lat))

# 2b. Do sau (mean)
print("[3/4] Dang chay Cluster Bootstrap (200 lan) cho Do sau (Mean)...")
depth_full = pd.read_csv(OUT / "e1_depth_full_stats.csv")
_, dep_b0, dep_b2, n_ds_dep = run_cluster_bootstrap(read_pq(TMP_DIR / "depth_ds.parquet"), OUT / "e1_depth_full_stats.csv", 1.0, N_BOOT, SEED + 1)
summary_rows.append(summarize_boot("Depth (Mean)", "m/decade", "M0", float(depth_full["ols_m0_mean"].median()), dep_b0, n_ds_dep))
summary_rows.append(summarize_boot("Depth (Mean)", "m/decade", "M2", float(depth_full["ols_m2_mean"].median()), dep_b2, n_ds_dep))

# 2c. O nhiet & RQ3 Delta T (Toan cau + NH + SH)
print("[4/4] Dang chay Cluster Bootstrap (200 lan) cho O nhiet & RQ3...")
temp_full = pd.read_csv(OUT / "e1_e2_temp_full_stats.csv")
temp_pairs, tmp_b0, tmp_b2, n_ds_tmp = run_cluster_bootstrap(read_pq(TMP_DIR / "temp_ds.parquet"), OUT / "e1_e2_temp_full_stats.csv", 1.0, N_BOOT, SEED + 2)
temp_aligned = temp_pairs.merge(temp_full, on=["species_id", "hemisphere"], how="left")
base_vec = temp_aligned["ols_base_matched"].to_numpy(dtype=np.float64)
nh_mask = (temp_aligned["hemisphere"] == "NH").to_numpy()
sh_mask = (temp_aligned["hemisphere"] == "SH").to_numpy()

summary_rows.append(summarize_boot("Thermal Niche", "degC/decade", "M0", float(temp_aligned["ols_m0"].median()), tmp_b0, n_ds_tmp))
summary_rows.append(summarize_boot("Thermal Niche", "degC/decade", "M2", float(temp_aligned["ols_m2"].median()), tmp_b2, n_ds_tmp))

# RQ3 Delta T = slope_obs - slope_base_matched
delta_b0 = tmp_b0 - base_vec[None, :]
delta_b2 = tmp_b2 - base_vec[None, :]
summary_rows.append(summarize_boot("RQ3 Delta T (Global)", "degC/decade", "M0", float(temp_aligned["delta_ols_m0"].median()), delta_b0, n_ds_tmp))
summary_rows.append(summarize_boot("RQ3 Delta T (Global)", "degC/decade", "M2", float(temp_aligned["delta_ols_m2"].median()), delta_b2, n_ds_tmp))
summary_rows.append(summarize_boot("RQ3 Delta T (NH)", "degC/decade", "M2", float(temp_aligned.loc[nh_mask, "delta_ols_m2"].median()), delta_b2, n_ds_tmp, nh_mask))
summary_rows.append(summarize_boot("RQ3 Delta T (SH)", "degC/decade", "M2", float(temp_aligned.loc[sh_mask, "delta_ols_m2"].median()), delta_b2, n_ds_tmp, sh_mask))

# Luu ket qua va don thu muc tam
res_df = pd.DataFrame(summary_rows)
res_df.to_csv(OUT / "e1_e2_cluster_bootstrap_ci.csv", index=False)
shutil.rmtree(TMP_DIR, ignore_errors=True)

elapsed = round(time.perf_counter() - t0, 1)
meta = {
    "script": "scripts/4_experiments/d_e1_e2_cluster_bootstrap.py",
    "cluster_unit": "dataset_id",
    "n_bootstrap": N_BOOT,
    "seed": SEED,
    "n_datasets": {"lat": n_ds_lat, "depth": n_ds_dep, "temp": n_ds_tmp},
    "elapsed_seconds": elapsed,
}
(OUT / "e1_e2_cluster_bootstrap_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

print("\n=== DATASET-CLUSTER BOOTSTRAP 95% CI (B = 200, CLUSTER = dataset_id) ===")
print(res_df.to_string(index=False))
print(f"\nDa luu data/outputs/e1_e2_cluster_bootstrap_ci.csv (hoan tat trong {elapsed} giay).")
