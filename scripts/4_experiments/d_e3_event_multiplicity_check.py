"""(E3 Addendum) - Audit within-event row multiplicity & event-level M2 sensitivity.

Checks whether applying M2 inverse-effort weight (1 / E_{g,t}) at the raw occurrence-row
level vs. collapsing to unique (species_id, event_key) presence alters any E1/E2/E3 conclusions
across Latitude, Depth, and Realized Thermal Niche / RQ3 Delta T.
"""

import json
import time
from pathlib import Path

from pyspark.sql import SparkSession

ROOT = Path(__file__).resolve().parents[2]
CLEAN = ROOT / "data/clean"
OUT = ROOT / "data/outputs"

t0 = time.perf_counter()

spark = (
    SparkSession.builder
    .appName("MRS_E3_Event_Multiplicity_Audit")
    .master("local[4]")
    .config("spark.driver.memory", "12g")
    .config("spark.sql.session.timeZone", "UTC")
    .config("spark.sql.shuffle.partitions", "64")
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

# 1. Measure within-event multiplicity in obis_fish
mult_stats = spark.sql("""
    WITH per_sp_ev AS (
        SELECT species_id, event_key, COUNT(*) AS rows_per_sp_ev
        FROM obisFish
        GROUP BY species_id, event_key
    )
    SELECT
        SUM(rows_per_sp_ev) AS total_rows,
        COUNT(*) AS unique_sp_event_pairs,
        ROUND(SUM(rows_per_sp_ev) * 1.0 / COUNT(*), 4) AS mean_rows_per_pair,
        ROUND(COUNT(*) FILTER (WHERE rows_per_sp_ev = 1) * 100.0 / COUNT(*), 2) AS pct_pairs_single_row,
        ROUND(COUNT(*) FILTER (WHERE rows_per_sp_ev > 1) * 100.0 / COUNT(*), 2) AS pct_pairs_multi_row,
        SUM(rows_per_sp_ev) FILTER (WHERE rows_per_sp_ev > 1) AS rows_in_multi_pairs,
        ROUND(SUM(rows_per_sp_ev) FILTER (WHERE rows_per_sp_ev > 1) * 100.0 / SUM(rows_per_sp_ev), 2) AS pct_rows_in_multi_pairs,
        percentile_approx(rows_per_sp_ev, array(0.5, 0.9, 0.95, 0.99)) AS pcts_rows_per_pair,
        MAX(rows_per_sp_ev) AS max_rows_per_pair
    FROM per_sp_ev
""").collect()[0].asDict()

print("=== 1. WITHIN-EVENT MULTIPLICITY AUDIT (obis_fish) ===")
print(json.dumps(mult_stats, indent=2, default=str))

# 2. Event-level deduplicated Latitude (M0, M1, M2)
lat_ev = spark.sql("""
    WITH ev_dedup AS (
        SELECT
            species_id,
            CASE WHEN grid_lat >= 0 THEN 'NH' ELSE 'SH' END AS hemisphere,
            year, grid_lat, grid_lon, event_key,
            AVG(ABS(lat)) AS abs_lat
        FROM obisFish
        GROUP BY species_id, CASE WHEN grid_lat >= 0 THEN 'NH' ELSE 'SH' END, year, grid_lat, grid_lon, event_key
    ),
    linked AS (
        SELECT
            r.species_id, r.hemisphere, r.year, r.abs_lat, r.grid_lat, r.grid_lon,
            1.0 / ef.effort_events AS w
        FROM ev_dedup r
        JOIN eligibleSp e USING (species_id)
        JOIN effort ef USING (grid_lat, grid_lon, year)
        WHERE e.eligible_lat = true
    ),
    m0_m2 AS (
        SELECT
            species_id, hemisphere, year,
            AVG(abs_lat) AS lat_m0,
            SUM(w * abs_lat) / SUM(w) AS lat_m2
        FROM linked
        GROUP BY species_id, hemisphere, year
    ),
    m1_cell AS (
        SELECT species_id, hemisphere, year, grid_lat, grid_lon, AVG(abs_lat) AS cell_lat
        FROM linked
        GROUP BY species_id, hemisphere, year, grid_lat, grid_lon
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
        'event_level_dedup' AS variant,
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

print("\n=== 2. EVENT-LEVEL DEDUP LATITUDE (M0 vs M1 vs M2) ===")
print(json.dumps(lat_ev, indent=2, default=str))

# 3. Event-level deduplicated Depth (Mean & Median)
depth_ev = spark.sql("""
    WITH ev_dedup AS (
        SELECT
            species_id,
            CASE WHEN grid_lat >= 0 THEN 'NH' ELSE 'SH' END AS hemisphere,
            year, grid_lat, grid_lon, event_key,
            percentile_approx(depth_m, 0.5) AS ev_depth_med,
            AVG(depth_m) AS ev_depth_mean
        FROM obisFish
        WHERE depth_clean_ok = true
        GROUP BY species_id, CASE WHEN grid_lat >= 0 THEN 'NH' ELSE 'SH' END, year, grid_lat, grid_lon, event_key
    ),
    linked AS (
        SELECT
            r.species_id, r.hemisphere, r.year, r.ev_depth_med, r.ev_depth_mean,
            1.0 / ef.effort_events_depth AS w
        FROM ev_dedup r
        JOIN eligibleSp e USING (species_id)
        JOIN effort ef USING (grid_lat, grid_lon, year)
        WHERE e.eligible_depth = true AND ef.effort_events_depth > 0
    ),
    w_ord AS (
        SELECT
            species_id, hemisphere, year, ev_depth_med,
            SUM(w) OVER (PARTITION BY species_id, hemisphere, year ORDER BY ev_depth_med ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS cum_w,
            SUM(w) OVER (PARTITION BY species_id, hemisphere, year) AS tot_w
        FROM linked
    ),
    m2_med AS (
        SELECT species_id, hemisphere, year, MIN(ev_depth_med) AS d_m2_med
        FROM w_ord
        WHERE cum_w >= 0.5 * tot_w
        GROUP BY species_id, hemisphere, year
    ),
    m0_m2 AS (
        SELECT
            species_id, hemisphere, year,
            percentile_approx(ev_depth_med, 0.5) AS d_m0_med,
            AVG(ev_depth_mean) AS d_m0_mean,
            SUM(w * ev_depth_mean) / SUM(w) AS d_m2_mean
        FROM linked
        GROUP BY species_id, hemisphere, year
    ),
    annual AS (
        SELECT * FROM m0_m2 JOIN m2_med USING (species_id, hemisphere, year)
    ),
    trends AS (
        SELECT
            species_id, hemisphere,
            regr_slope(d_m0_med, year) * 10 AS s_m0_med,
            regr_slope(d_m2_med, year) * 10 AS s_m2_med,
            regr_slope(d_m0_mean, year) * 10 AS s_m0_mean,
            regr_slope(d_m2_mean, year) * 10 AS s_m2_mean
        FROM annual
        GROUP BY species_id, hemisphere
        HAVING COUNT(*) >= 15
           AND COUNT(*) FILTER (WHERE year BETWEEN 1993 AND 2008) >= 5
           AND COUNT(*) FILTER (WHERE year BETWEEN 2009 AND 2024) >= 5
    )
    SELECT
        COUNT(*) AS n_series,
        ROUND(percentile_approx(s_m0_med, 0.5), 3) AS med_m0_depth_med,
        ROUND(percentile_approx(s_m2_med, 0.5), 3) AS med_m2_depth_med,
        ROUND(percentile_approx(s_m0_mean, 0.5), 3) AS med_m0_depth_mean,
        ROUND(percentile_approx(s_m2_mean, 0.5), 3) AS med_m2_depth_mean
    FROM trends
""").collect()[0].asDict()

print("\n=== 3. EVENT-LEVEL DEDUP DEPTH ===")
print(json.dumps(depth_ev, indent=2, default=str))

# 4. Event-level deduplicated Thermal Niche (using dataset_id + grid_lat + grep_lon + month + depth_level_m proxy since event_key is in obisFish)
temp_ev = spark.sql("""
    WITH ev_dedup AS (
        SELECT
            species_id, hemisphere, year, month, grid_lat, grep_lon, dataset_id,
            AVG(thetao_mean) AS ev_temp,
            FIRST(effort_events_depth) AS effort_events_depth
        FROM fishTemp
        WHERE thetao_mean IS NOT NULL
        GROUP BY species_id, hemisphere, year, month, grid_lat, grep_lon, dataset_id
    ),
    annual AS (
        SELECT
            species_id, hemisphere, year,
            AVG(ev_temp) AS t_m0,
            SUM((1.0 / effort_events_depth) * ev_temp) / SUM(1.0 / effort_events_depth) AS t_m2
        FROM ev_dedup
        GROUP BY species_id, hemisphere, year
    ),
    trends AS (
        SELECT
            species_id, hemisphere,
            regr_slope(t_m0, year) * 10 AS s_m0,
            regr_slope(t_m2, year) * 10 AS s_m2
        FROM annual
        GROUP BY species_id, hemisphere
        HAVING COUNT(*) >= 15
           AND COUNT(*) FILTER (WHERE year BETWEEN 1993 AND 2008) >= 5
           AND COUNT(*) FILTER (WHERE year BETWEEN 2009 AND 2024) >= 5
    )
    SELECT
        COUNT(*) AS n_series,
        ROUND(percentile_approx(s_m0, 0.5), 3) AS med_m0_temp,
        ROUND(percentile_approx(s_m2, 0.5), 3) AS med_m2_temp,
        ROUND(COUNT(*) FILTER (WHERE s_m2 > 0) * 100.0 / COUNT(*), 2) AS pct_warming_m2
    FROM trends
""").collect()[0].asDict()

print("\n=== 4. EVENT-LEVEL DEDUP THERMAL NICHE ===")
print(json.dumps(temp_ev, indent=2, default=str))

out = {
    "within_event_multiplicity": mult_stats,
    "event_dedup_latitude": lat_ev,
    "event_dedup_depth": depth_ev,
    "event_dedup_thermal": temp_ev,
    "elapsed_seconds": round(time.perf_counter() - t0, 1),
}
(OUT / "e3_event_multiplicity_audit.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
print(f"\nSaved data/outputs/e3_event_multiplicity_audit.json in {out['elapsed_seconds']}s.")
spark.stop()
