"""(E3) - RQ4 Do phu du lieu & Kiem tra do nhay (thuan Spark SQL).

Phan A (RQ4 - Do phu & thieu du lieu, khong loc bo nhom thieu du lieu):
  1. Do phu theo 6 vung dia ly (region_band: NH/SH x Tropical/Temperate/Polar)
  2. Do phu theo 7 lop ca bien (class)
  3. Do phu theo 32 nam (1993-2024)
  4. Kiem ke tach ro ly do khong ghep duoc GREP (>2000m / o dat lien / sau hon day mo hinh)

Phan B (Kiem tra do nhay tren xu huong vi do M0, M1, M2):
  1. Baseline (luoi 0.25 deg, M2 chuan)
  2. M2 chan tran trong so cap = 0.5
  3. Doi kich thuoc luoi 0.25 deg -> 1.0 deg
  4. Bo loai nuoc lo (brackish IS NOT TRUE)
  5. Khu trung lap cheo nguon (CDD)
  6. Gom duy nhat cap su kien (event-level deduplication: 1 dong / (species_id, event_key))
  7. Leave-One-Dataset-Out: lan luot bo Top 1, Top 2, Top 3 dataset lon nhat
"""

import csv
import json
import time
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession

ROOT = Path(__file__).resolve().parents[2]
CLEAN = ROOT / "data/clean"
OUT = ROOT / "data/outputs"

t0 = time.perf_counter()

spark = (
    SparkSession.builder
    .appName("MRS_E3_Coverage_Sensitivity")
    .master("local[4]")
    .config("spark.driver.memory", "12g")
    .config("spark.sql.session.timeZone", "UTC")
    .config("spark.sql.shuffle.partitions", "64")
    .getOrCreate()
)


def save_csv(rows: list[dict], out_path: Path) -> None:
    if not rows:
        return
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def df_to_dicts(df: DataFrame) -> list[dict]:
    return [r.asDict() for r in df.collect()]


# Doc cac bang sach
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

grep3d = spark.read.option("pathGlobFilter", "*.parquet").parquet(str(CLEAN / "grep_obis_3d"))
grep3d.createOrReplaceTempView("grep3d")

# ==============================================================================
# PHAN A: RQ4 - DO PHU KHONG GIAN, THOI GIAN, PHAN LOAI & KIEM KE GHEP GREP
# ==============================================================================
print("[1/5] RQ4: Do phu theo 6 vung dia ly (region_band)...")
cov_region = spark.sql("""
    SELECT
        g.region_band,
        g.hemisphere,
        g.lat_zone,
        COUNT(*) AS n_rows,
        ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2) AS pct_global_rows,
        COUNT(DISTINCT species_id) AS n_species_total,
        COUNT(DISTINCT CASE WHEN e.eligible_lat THEN species_id END) AS n_species_elig_lat,
        COUNT(DISTINCT CASE WHEN e.eligible_depth THEN species_id END) AS n_species_elig_depth,
        COUNT(DISTINCT CASE WHEN e.eligible_3d THEN species_id END) AS n_species_elig_3d,
        COUNT(DISTINCT f.dataset_id) AS n_datasets,
        COUNT(DISTINCT struct(grid_lat, grid_lon)) AS n_grid_cells,
        ROUND(COUNT(*) FILTER (WHERE f.month_valid = true) * 100.0 / COUNT(*), 2) AS pct_month_valid,
        ROUND(COUNT(*) FILTER (WHERE f.depth_clean_ok = true) * 100.0 / COUNT(*), 2) AS pct_depth_clean_ok,
        ROUND(COUNT(*) FILTER (WHERE f.month_valid = true AND f.depth_clean_ok = true) * 100.0 / COUNT(*), 2) AS pct_3d_ready
    FROM obisFish f
    JOIN grid g USING (grid_lat, grid_lon)
    LEFT JOIN eligibleSp e USING (species_id)
    GROUP BY g.region_band, g.hemisphere, g.lat_zone
    ORDER BY n_rows DESC
""")
cov_region_rows = df_to_dicts(cov_region)
save_csv(cov_region_rows, OUT / "e3_rq4_coverage_by_region.csv")
cov_region.show(truncate=False)

print("[2/5] RQ4: Do phu theo 7 lop ca bien (class)...")
cov_class = spark.sql("""
    SELECT
        f.class,
        COUNT(*) AS n_rows,
        ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 3) AS pct_global_rows,
        COUNT(DISTINCT species_id) AS n_species_total,
        COUNT(DISTINCT CASE WHEN e.eligible_lat THEN species_id END) AS n_species_elig_lat,
        ROUND(COUNT(DISTINCT CASE WHEN e.eligible_lat THEN species_id END) * 100.0 / COUNT(DISTINCT species_id), 2) AS pct_sp_elig_lat,
        COUNT(DISTINCT CASE WHEN e.eligible_depth THEN species_id END) AS n_species_elig_depth,
        COUNT(DISTINCT CASE WHEN e.eligible_3d THEN species_id END) AS n_species_elig_3d,
        ROUND(COUNT(*) FILTER (WHERE f.month_valid = true) * 100.0 / COUNT(*), 2) AS pct_month_valid,
        ROUND(COUNT(*) FILTER (WHERE f.depth_clean_ok = true) * 100.0 / COUNT(*), 2) AS pct_depth_clean_ok
    FROM obisFish f
    LEFT JOIN eligibleSp e USING (species_id)
    GROUP BY f.class
    ORDER BY n_rows DESC
""")
cov_class_rows = df_to_dicts(cov_class)
save_csv(cov_class_rows, OUT / "e3_rq4_coverage_by_class.csv")
cov_class.show(truncate=False)

print("[3/5] RQ4: Do phu theo 32 nam (1993-2024) & kiem ke ghep GREP...")
cov_year = spark.sql("""
    SELECT
        year,
        COUNT(*) AS n_rows,
        COUNT(DISTINCT species_id) AS n_species,
        COUNT(DISTINCT dataset_id) AS n_datasets,
        COUNT(DISTINCT event_key) AS n_events,
        COUNT(DISTINCT struct(grid_lat, grid_lon)) AS n_grid_cells,
        ROUND(COUNT(*) FILTER (WHERE month_valid = true) * 100.0 / COUNT(*), 2) AS pct_month_valid,
        ROUND(COUNT(*) FILTER (WHERE depth_clean_ok = true) * 100.0 / COUNT(*), 2) AS pct_depth_clean_ok
    FROM obisFish
    GROUP BY year
    ORDER BY year
""")
save_csv(df_to_dicts(cov_year), OUT / "e3_rq4_coverage_by_year.csv")

grep_audit = spark.sql("""
    WITH grep_cells AS (
        SELECT grid_lat, grid_lon, MAX(depth_level_m) AS max_grep_depth
        FROM grep3d
        GROUP BY grid_lat, grid_lon
    )
    SELECT
        COUNT(*) AS total_3d_rows,
        COUNT(*) FILTER (WHERE f.thetao_mean IS NOT NULL) AS matched_rows,
        ROUND(COUNT(*) FILTER (WHERE f.thetao_mean IS NOT NULL) * 100.0 / COUNT(*), 2) AS pct_matched,
        COUNT(*) FILTER (WHERE f.depth_m > 2000) AS unmatched_gt_2000m,
        ROUND(COUNT(*) FILTER (WHERE f.depth_m > 2000) * 100.0 / COUNT(*), 2) AS pct_gt_2000m,
        COUNT(*) FILTER (WHERE f.depth_m <= 2000 AND f.thetao_mean IS NULL AND c.grid_lat IS NULL) AS unmatched_grep_land_cell,
        ROUND(COUNT(*) FILTER (WHERE f.depth_m <= 2000 AND f.thetao_mean IS NULL AND c.grid_lat IS NULL) * 100.0 / COUNT(*), 2) AS pct_grep_land_cell,
        COUNT(*) FILTER (WHERE f.depth_m <= 2000 AND f.thetao_mean IS NULL AND c.grid_lat IS NOT NULL AND f.depth_level_m > c.max_grep_depth) AS unmatched_below_seafloor,
        ROUND(COUNT(*) FILTER (WHERE f.depth_m <= 2000 AND f.thetao_mean IS NULL AND c.grid_lat IS NOT NULL AND f.depth_level_m > c.max_grep_depth) * 100.0 / COUNT(*), 2) AS pct_below_seafloor,
        COUNT(*) FILTER (WHERE f.depth_m <= 2000 AND f.thetao_mean IS NULL AND c.grid_lat IS NOT NULL AND f.depth_level_m <= c.max_grep_depth) AS unmatched_other
    FROM fishTemp f
    LEFT JOIN grep_cells c
      ON f.grid_lat = c.grid_lat AND f.grep_lon = c.grid_lon
""")
grep_audit_rows = df_to_dicts(grep_audit)
save_csv(grep_audit_rows, OUT / "e3_rq4_grep_match_audit.csv")
grep_audit.show(vertical=True)

# Top 10 dataset lon nhat trong obis_fish (de lam Leave-One-Dataset-Out)
top_ds_df = spark.sql("""
    SELECT
        dataset_id,
        COUNT(*) AS n_rows,
        ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2) AS pct_total_rows,
        COUNT(DISTINCT species_id) AS n_species,
        MIN(year) AS min_year,
        MAX(year) AS max_year
    FROM obisFish
    WHERE dataset_id IS NOT NULL
    GROUP BY dataset_id
    ORDER BY n_rows DESC
    LIMIT 10
""")
top_ds_rows = df_to_dicts(top_ds_df)
save_csv(top_ds_rows, OUT / "e3_top_datasets.csv")
print("[4/5] Top 5 dataset lon nhat trong obis_fish:")
top_ds_df.show(5, truncate=False)


# ==============================================================================
# PHAN B: KIEM TRA DO NHAY (SENSITIVITY ANALYSIS) TREN XU HUONG VI DO
# ==============================================================================
def eval_lat_sensitivity(
    label: str,
    base_sql: str,
    use_cap05: bool = False,
) -> dict:
    """Chay quy trinh M0/M1/M2 + regr_slope chuan tren 1 bien the dau vao."""
    w_expr = "LEAST(1.0 / eff.effort_ev, 0.5)" if use_cap05 else "1.0 / eff.effort_ev"
    res = spark.sql(f"""
        WITH raw_in AS (
            {base_sql}
        ),
        eff AS (
            SELECT g_lat, g_lon, year, COUNT(DISTINCT event_key) AS effort_ev
            FROM raw_in
            GROUP BY g_lat, g_lon, year
        ),
        linked AS (
            SELECT
                species_id, r.hemisphere, year, r.lat, g_lat, g_lon,
                {w_expr} AS w
            FROM raw_in r
            JOIN eligibleSp e USING (species_id)
            JOIN eff USING (g_lat, g_lon, year)
            WHERE e.eligible_lat = true
        ),
        m0_m2 AS (
            SELECT
                species_id, hemisphere, year,
                AVG(ABS(lat)) AS lat_m0,
                SUM(w * ABS(lat)) / SUM(w) AS lat_m2
            FROM linked
            GROUP BY species_id, hemisphere, year
        ),
        m1_cell AS (
            SELECT species_id, hemisphere, year, g_lat, g_lon, AVG(ABS(lat)) AS cell_lat
            FROM linked
            GROUP BY species_id, hemisphere, year, g_lat, g_lon
        ),
        m1 AS (
            SELECT species_id, hemisphere, year, AVG(cell_lat) AS lat_m1
            FROM m1_cell
            GROUP BY species_id, hemisphere, year
        ),
        annual AS (
            SELECT * FROM m0_m2 JOIN m1 USING (species_id, hemisphere, year)
        ),
        trends AS (
            SELECT
                species_id, hemisphere,
                regr_slope(lat_m0, year) * 111.1 * 10 AS s_m0,
                regr_slope(lat_m1, year) * 111.1 * 10 AS s_m1,
                regr_slope(lat_m2, year) * 111.1 * 10 AS s_m2
            FROM annual
            GROUP BY species_id, hemisphere
            HAVING COUNT(*) >= 15
               AND COUNT(*) FILTER (WHERE year BETWEEN 1993 AND 2008) >= 5
               AND COUNT(*) FILTER (WHERE year BETWEEN 2009 AND 2024) >= 5
        )
        SELECT
            '{label}' AS variant,
            COUNT(*) AS n_series,
            ROUND(percentile_approx(s_m0, 0.5), 3) AS med_m0_km,
            ROUND(percentile_approx(s_m1, 0.5), 3) AS med_m1_km,
            ROUND(percentile_approx(s_m2, 0.5), 3) AS med_m2_km,
            ROUND(COUNT(*) FILTER (WHERE s_m0 > 0) * 100.0 / COUNT(*), 2) AS pct_poleward_m0,
            ROUND(COUNT(*) FILTER (WHERE s_m1 > 0) * 100.0 / COUNT(*), 2) AS pct_poleward_m1,
            ROUND(COUNT(*) FILTER (WHERE s_m2 > 0) * 100.0 / COUNT(*), 2) AS pct_poleward_m2,
            ROUND(COUNT(*) FILTER (WHERE s_m0 * s_m2 < 0) * 100.0 / COUNT(*), 2) AS pct_rev_m2,
            ROUND(percentile_approx(ABS(s_m2 - s_m0), 0.5), 2) AS med_abs_diff_m2
        FROM trends
    """).collect()[0].asDict()
    print(f"   -> {label:24s} | n={res['n_series']:,} | M0={res['med_m0_km']:+.2f} | M1={res['med_m1_km']:+.2f} | M2={res['med_m2_km']:+.2f} km/dec | rev={res['pct_rev_m2']}%")
    return res


print("[5/5] Chay 9 kich ban kiem tra do nhay (Sensitivity Analysis)...")
sens_rows = []

base_025 = """
    SELECT species_id, CASE WHEN grid_lat >= 0 THEN 'NH' ELSE 'SH' END AS hemisphere,
           year, lat, grid_lat AS g_lat, grid_lon AS g_lon, event_key
    FROM obisFish
"""
sens_rows.append(eval_lat_sensitivity("baseline_0.25deg", base_025, use_cap05=False))
sens_rows.append(eval_lat_sensitivity("m2_weight_cap_0.5", base_025, use_cap05=True))

grid_1deg = """
    SELECT species_id, CASE WHEN grid_lat >= 0 THEN 'NH' ELSE 'SH' END AS hemisphere,
           year, lat, CAST(ROUND(lat, 0) AS DOUBLE) AS g_lat, CAST(ROUND(lon, 0) AS DOUBLE) AS g_lon, event_key
    FROM obisFish
"""
sens_rows.append(eval_lat_sensitivity("grid_1.0deg", grid_1deg))

no_brackish = """
    SELECT species_id, CASE WHEN grid_lat >= 0 THEN 'NH' ELSE 'SH' END AS hemisphere,
           year, lat, grid_lat AS g_lat, grid_lon AS g_lon, event_key
    FROM obisFish
    WHERE brackish IS NOT TRUE
"""
sens_rows.append(eval_lat_sensitivity("exclude_brackish", no_brackish))

dedup_cdd = """
    SELECT species_id, hemisphere, year, lat, g_lat, g_lon, event_key
    FROM (
        SELECT
            species_id,
            CASE WHEN grid_lat >= 0 THEN 'NH' ELSE 'SH' END AS hemisphere,
            year, lat, grid_lat AS g_lat, grid_lon AS g_lon, event_key,
            ROW_NUMBER() OVER (
                PARTITION BY species_id, ROUND(lat, 4), ROUND(lon, 4), date_start
                ORDER BY dataset_id, record_id
            ) AS rn
        FROM obisFish
    )
    WHERE rn = 1
"""
sens_rows.append(eval_lat_sensitivity("dedup_cdd", dedup_cdd))

event_level_dedup = """
    SELECT
        species_id,
        CASE WHEN grid_lat >= 0 THEN 'NH' ELSE 'SH' END AS hemisphere,
        year,
        AVG(lat) AS lat,
        grid_lat AS g_lat,
        grid_lon AS g_lon,
        event_key
    FROM obisFish
    GROUP BY species_id, CASE WHEN grid_lat >= 0 THEN 'NH' ELSE 'SH' END, year, grid_lat, grid_lon, event_key
"""
sens_rows.append(eval_lat_sensitivity("event_level_dedup", event_level_dedup))

# Leave-One-Dataset-Out cho Top 3 dataset lon nhat
for rank in range(min(3, len(top_ds_rows))):
    ds_id = top_ds_rows[rank]["dataset_id"]
    ds_pct = top_ds_rows[rank]["pct_total_rows"]
    lodo_sql = f"""
        SELECT species_id, CASE WHEN grid_lat >= 0 THEN 'NH' ELSE 'SH' END AS hemisphere,
               year, lat, grid_lat AS g_lat, grid_lon AS g_lon, event_key
        FROM obisFish
        WHERE dataset_id IS NULL OR dataset_id <> '{ds_id}'
    """
    sens_rows.append(eval_lat_sensitivity(f"lodo_drop_top{rank+1}_{ds_pct}pct", lodo_sql))

save_csv(sens_rows, OUT / "e3_sensitivity_summary.csv")

elapsed = round(time.perf_counter() - t0, 1)
meta = {
    "script": "scripts/4_experiments/d_e3_coverage_sensitivity.py",
    "top3_datasets_dropped": [
        {"rank": i + 1, "dataset_id": str(top_ds_rows[i]["dataset_id"]), "pct_total_rows": float(top_ds_rows[i]["pct_total_rows"])}
        for i in range(min(3, len(top_ds_rows)))
    ],
    "elapsed_seconds": elapsed,
}
(OUT / "e3_run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

print(f"\nHoan tat toan bo E3 (RQ4 + Do nhay) trong {elapsed} giay.")
spark.stop()
