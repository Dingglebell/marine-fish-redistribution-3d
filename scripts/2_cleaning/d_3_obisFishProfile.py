import json
import time
from pathlib import Path
from pyspark.sql import SparkSession, functions as F

t0 = time.perf_counter()

FISH_CLASSES = (
    "Teleostei",
    "Elasmobranchii",
    "Chondrostei",
    "Holocephali",
    "Myxini",
    "Petromyzonti",
    "Coelacanthi",
)

spark = (
    SparkSession.builder
    .appName("OBIS_Fish_Profile")
    .master("local[4]")
    .config("spark.driver.memory", "8g")
    .config("spark.sql.session.timeZone", "UTC")
    .config("spark.sql.shuffle.partitions", "64")
    .getOrCreate()
)

clean = spark.read.parquet("data/clean/obis")

# Chi giu cac cot can thiet va loc tap 7 lop ca bien (1993-2024, hien dien, du toa do)
fish = (
    clean
    .select(
        "dataset_id", "species_id", "class", "year", "month",
        "month_valid", "depth_valid", "date_start", "date_end",
        "lat", "lon", "coordinate_uncertainty_m",
        "depth_m", "min_depth_m", "max_depth_m",
        "bathymetry_m", "shoredistance_m", "brackish", "flags",
        "absence", "marine",
    )
    .where(
        "absence IS NOT TRUE "
        "AND marine = true "
        "AND species_id IS NOT NULL "
        "AND lat BETWEEN -90 AND 90 "
        "AND lon BETWEEN -180 AND 180"
    )
    .filter(F.col("class").isin(*FISH_CLASSES))
)

# 1. Tong quan chat luong, co canh bao (flags), do sau & sai so toa do
qc_row = spark.sql("""
    SELECT
        COUNT(*) AS n_fish_rows,
        COUNT(DISTINCT species_id) AS n_fish_species,
        COUNT(DISTINCT dataset_id) AS n_datasets,
        COUNT(*) FILTER (WHERE month_valid = true) AS n_valid_month,
        COUNT(*) FILTER (WHERE depth_valid = true) AS n_valid_depth,
        COUNT(*) FILTER (WHERE month_valid = true AND depth_valid = true) AS n_valid_both,
        COUNT(*) FILTER (WHERE brackish = true) AS n_brackish_true,
        COUNT(*) FILTER (WHERE array_contains(flags, 'ON_LAND')) AS n_flag_on_land,
        COUNT(*) FILTER (WHERE shoredistance_m < 0) AS n_shore_neg,
        COUNT(*) FILTER (WHERE array_contains(flags, 'DEPTH_EXCEEDS_BATH')) AS n_flag_depth_exceeds_bath,
        COUNT(*) FILTER (WHERE coordinate_uncertainty_m IS NOT NULL) AS n_has_coord_unc,
        COUNT(*) FILTER (WHERE coordinate_uncertainty_m > 25000) AS n_coord_unc_gt_25km,
        COUNT(*) FILTER (WHERE depth_valid = true AND min_depth_m IS NOT NULL AND max_depth_m IS NOT NULL AND (max_depth_m - min_depth_m) > 50) AS n_depth_span_gt_50m,
        COUNT(*) FILTER (WHERE depth_valid = true AND min_depth_m IS NOT NULL AND max_depth_m IS NOT NULL AND (max_depth_m - min_depth_m) > 100) AS n_depth_span_gt_100m,
        COUNT(*) FILTER (WHERE depth_valid = true AND min_depth_m IS NOT NULL AND max_depth_m IS NOT NULL AND (max_depth_m - min_depth_m) > 200) AS n_depth_span_gt_200m
    FROM {t}
""", t=fish).collect()[0].asDict()

print("=== 1. TỔNG QUAN CHẤT LƯỢNG TẬP CÁ BIỂN (7 LỚP, 1993–2024) ===")
for k, v in qc_row.items():
    print(f"{k:28s}: {v:,}")

# 2. Phan bo do sau (de chot dai tang sau GREP cho B)
depth_row = spark.sql("""
    SELECT
        COUNT(*) AS n_depth_valid,
        MIN(depth_m) AS min_depth,
        MAX(depth_m) AS max_depth,
        percentile_approx(depth_m, array(0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 0.995, 0.999)) AS pcts,
        COUNT(*) FILTER (WHERE depth_m <= 200)  AS n_le_200m,
        COUNT(*) FILTER (WHERE depth_m <= 500)  AS n_le_500m,
        COUNT(*) FILTER (WHERE depth_m <= 1000) AS n_le_1000m,
        COUNT(*) FILTER (WHERE depth_m <= 1500) AS n_le_1500m,
        COUNT(*) FILTER (WHERE depth_m <= 2000) AS n_le_2000m,
        COUNT(*) FILTER (WHERE depth_m <= 3000) AS n_le_3000m
    FROM {t}
    WHERE depth_valid = true
""", t=fish).collect()[0].asDict()

pct_labels = ["p25", "p50", "p75", "p90", "p95", "p99", "p99_5", "p99_9"]
depth_pcts = {lbl: round(float(val), 2) for lbl, val in zip(pct_labels, depth_row.pop("pcts"))}
depth_row["percentiles_m"] = depth_pcts

print("\n=== 2. PHÂN BỐ ĐỘ SÂU CÁ BIỂN (CHỐT DẢI TẦNG SÂU GREP) ===")
print(f"min / max (m) : {depth_row['min_depth']} / {depth_row['max_depth']}")
print(f"percentiles   : {depth_pcts}")
n_dv = depth_row["n_depth_valid"]
for m in [200, 500, 1000, 1500, 2000, 3000]:
    cnt = depth_row[f"n_le_{m}m"]
    print(f"<= {m:4d} m     : {cnt:12,} ({cnt / n_dv * 100:.2f}%)")

# 3. Do ty le trung lap cheo nguon (Cross-Dataset Duplication - CDD)
cdd_row = spark.sql("""
    WITH dup_groups AS (
        SELECT
            species_id, lat, lon, date_start, date_end, depth_m,
            COUNT(*) AS n_rows,
            COUNT(DISTINCT dataset_id) AS n_datasets
        FROM {t}
        GROUP BY species_id, lat, lon, date_start, date_end, depth_m
        HAVING COUNT(DISTINCT dataset_id) > 1
    )
    SELECT
        COUNT(*) AS n_cdd_groups,
        COALESCE(SUM(n_rows), 0) AS n_cdd_rows
    FROM dup_groups
""", t=fish).collect()[0].asDict()

cdd_pct = cdd_row["n_cdd_rows"] / qc_row["n_fish_rows"] * 100
cdd_row["cdd_row_pct"] = round(cdd_pct, 3)

print("\n=== 3. TRÙNG LẶP CHÉO NGUỒN (CDD) TRÊN CÁ BIỂN ===")
print(f"Số nhóm CDD   : {cdd_row['n_cdd_groups']:,}")
print(f"Tổng dòng CDD : {cdd_row['n_cdd_rows']:,} ({cdd_pct:.3f}% tập cá biển)")

# 4. Do phu theo tung loai de chot nguong trong configuration/project.json
sp_elig = spark.sql("""
    WITH per_species AS (
        SELECT
            species_id,
            COUNT(*) AS n_rows,
            COUNT(DISTINCT year) AS n_years,
            COUNT(DISTINCT dataset_id) AS n_datasets,
            COUNT(DISTINCT year) FILTER (WHERE year <= 2008) AS n_years_early,
            COUNT(DISTINCT year) FILTER (WHERE year >= 2009) AS n_years_late,
            COUNT(*) FILTER (WHERE month_valid = true AND depth_valid = true) AS n_rows_3d,
            COUNT(DISTINCT year) FILTER (WHERE month_valid = true AND depth_valid = true) AS n_years_3d,
            COUNT(DISTINCT year) FILTER (WHERE month_valid = true AND depth_valid = true AND year <= 2008) AS n_years_3d_early,
            COUNT(DISTINCT year) FILTER (WHERE month_valid = true AND depth_valid = true AND year >= 2009) AS n_years_3d_late
        FROM {t}
        GROUP BY species_id
    )
    SELECT
        COUNT(*) AS total_fish_species,
        COUNT(*) FILTER (WHERE n_rows >= 50  AND n_years >= 10 AND n_years_early >= 3 AND n_years_late >= 3) AS sp_lat_r50_y10,
        COUNT(*) FILTER (WHERE n_rows >= 100 AND n_years >= 10 AND n_years_early >= 3 AND n_years_late >= 3) AS sp_lat_r100_y10,
        COUNT(*) FILTER (WHERE n_rows >= 100 AND n_years >= 15 AND n_years_early >= 5 AND n_years_late >= 5) AS sp_lat_r100_y15,
        COUNT(*) FILTER (WHERE n_rows >= 200 AND n_years >= 15 AND n_years_early >= 5 AND n_years_late >= 5) AS sp_lat_r200_y15,
        COUNT(*) FILTER (WHERE n_rows_3d >= 50  AND n_years_3d >= 10 AND n_years_3d_early >= 3 AND n_years_3d_late >= 3) AS sp_3d_r50_y10,
        COUNT(*) FILTER (WHERE n_rows_3d >= 100 AND n_years_3d >= 10 AND n_years_3d_early >= 3 AND n_years_3d_late >= 3) AS sp_3d_r100_y10,
        COUNT(*) FILTER (WHERE n_rows_3d >= 100 AND n_years_3d >= 15 AND n_years_3d_early >= 5 AND n_years_3d_late >= 5) AS sp_3d_r100_y15,
        COUNT(*) FILTER (WHERE n_rows_3d >= 200 AND n_years_3d >= 15 AND n_years_3d_early >= 5 AND n_years_3d_late >= 5) AS sp_3d_r200_y15
    FROM per_species
""", t=fish).collect()[0].asDict()

print("\n=== 4. SỐ LOÀI CÁ ĐẠT TỪNG BỘ NGƯỠNG ỨNG VIÊN (ĐỂ KHÓA project.json) ===")
for k, v in sp_elig.items():
    print(f"{k:22s}: {v:,}")

summary = {
    "fish_classes": list(FISH_CLASSES),
    "quality_overview": qc_row,
    "depth_distribution": depth_row,
    "cross_dataset_duplication": cdd_row,
    "species_eligibility_candidates": sp_elig,
    "elapsed_seconds": round(time.perf_counter() - t0, 1),
}

out_path = Path("data/outputs/obis_fish_profile.json")
out_path.parent.mkdir(parents=True, exist_ok=True)
with open(out_path, "w") as f:
    json.dump(summary, f, indent=2)

print(f"\nĐã lưu {out_path} — Hoàn tất trong {summary['elapsed_seconds']} giây")
spark.stop()
