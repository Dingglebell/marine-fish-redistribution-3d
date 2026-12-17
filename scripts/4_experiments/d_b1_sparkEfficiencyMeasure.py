"""(B1 / RQ5) - Danh gia hieu nang Big Data voi Apache Spark.

Spark scalability & cross-engine benchmark (B1):
  (a) Scaling theo so loi Spark: local[1], local[2], local[4], local[8] (cold vs warm, speedup, RAM JVM).
  (b) Scaling theo quy mo du lieu (local[4]): Nho (4 nam) -> Trung binh (16 nam) -> Toan bo (32 nam).
  (c) Doi chieu Spark vs DuckDB vs pandas tren tap con vua RAM (2022-2023):
      thoi gian, dinh RAM, va kiem chung sai khac so hoc = 0.
"""

import csv
import json
import os
import platform
import shutil
import time
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pyspark
from pyspark.sql import SparkSession

ROOT = Path(__file__).resolve().parents[2]
CLEAN = ROOT / "data/clean"
OUT = ROOT / "data/outputs"

SQL_LAT_M012 = """
    WITH linked AS (
        SELECT
            species_id,
            hemisphere,
            year,
            lat,
            grid_lat,
            grid_lon,
            1.0 / CAST(effort_events AS DOUBLE) AS raw_weight
        FROM obisFish
        JOIN eligibleSp USING (species_id)
        JOIN grid USING (grid_lat, grid_lon)
        JOIN effort USING (grid_lat, grid_lon, year)
        WHERE eligible_lat = true
          {year_filter}
    ),
    m0_m2 AS (
        SELECT
            species_id, hemisphere, year,
            AVG(ABS(lat)) AS lat_m0,
            SUM(raw_weight * ABS(lat)) / SUM(raw_weight) AS lat_m2
        FROM linked
        GROUP BY species_id, hemisphere, year
    ),
    cell_level AS (
        SELECT
            species_id, hemisphere, year, grid_lat, grid_lon,
            AVG(ABS(lat)) AS cell_lat
        FROM linked
        GROUP BY species_id, hemisphere, year, grid_lat, grid_lon
    ),
    m1 AS (
        SELECT
            species_id, hemisphere, year,
            AVG(cell_lat) AS lat_m1
        FROM cell_level
        GROUP BY species_id, hemisphere, year
    )
    SELECT species_id, hemisphere, year, lat_m0, lat_m1, lat_m2
    FROM m0_m2
    JOIN m1 USING (species_id, hemisphere, year)
"""


def read_proc_ram_gb(pid: str | int, field: str = "VmHWM:") -> float:
    """Doc RAM vat ly (GB) cua tien trinh tu /proc/<pid>/status (VmHWM = dinh, VmRSS = hien tai)."""
    with open(f"/proc/{pid}/status", encoding="utf-8") as f:
        for line in f:
            if line.startswith(field):
                return int(line.split()[1]) / (1024 * 1024)
    return 0.0


def get_jvm_ram_gb(spark: SparkSession) -> tuple[float, float]:
    """Tra ve (peak_ram_gb, current_ram_gb) cua tien trinh JVM dang chay PySpark."""
    jvm: Any = spark._jvm
    jvm_pid = jvm.java.lang.management.ManagementFactory.getRuntimeMXBean().getName().split("@")[0]
    return read_proc_ram_gb(jvm_pid, "VmHWM:"), read_proc_ram_gb(jvm_pid, "VmRSS:")


def register_spark_views(spark: SparkSession) -> None:
    spark.read.option("pathGlobFilter", "*.parquet").parquet(str(CLEAN / "obis_fish")).createOrReplaceTempView("obisFish")
    spark.read.option("pathGlobFilter", "*.parquet").parquet(str(CLEAN / "eligible_species.parquet")).createOrReplaceTempView("eligibleSp")
    spark.read.option("pathGlobFilter", "*.parquet").parquet(str(CLEAN / "grid_regions.parquet")).createOrReplaceTempView("grid")
    spark.read.option("pathGlobFilter", "*.parquet").parquet(str(CLEAN / "effort_grid_year.parquet")).createOrReplaceTempView("effort")


def save_csv(rows: list[dict], out_path: Path) -> None:
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def get_hardware_info() -> dict:
    cpu_model = "unknown"
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    cpu_model = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    mem_gb = 0.0
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    mem_gb = round(int(line.split()[1]) / (1024 * 1024), 2)
                    break
    except OSError:
        pass
    return {
        "os": platform.platform(),
        "cpu_model": cpu_model,
        "logical_cpus": os.cpu_count(),
        "wsl_ram_gb": mem_gb,
        "python_version": platform.python_version(),
        "pyspark_version": pyspark.__version__,
        "duckdb_version": duckdb.__version__,
        "pandas_version": pd.__version__,
    }


# ==============================================================================
# PHAN (c): DOI CHIEU SPARK vs DUCKDB vs PANDAS (TAP CON 2022-2023 + SAI SO = 0)
# (Chay truoc B1(a)/(b) de VmHWM cua JVM phan anh dung tap con 3.7M dong)
# ==============================================================================
print("\n=== B1(c): CROSS-TOOL VERIFICATION - SPARK vs DUCKDB vs PANDAS (2022-2023) ===")
spark_c = (
    SparkSession.builder
    .appName("B1c_Cross_Tool_Compare")
    .master("local[4]")
    .config("spark.driver.memory", "8g")
    .config("spark.sql.shuffle.partitions", "64")
    .config("spark.sql.session.timeZone", "UTC")
    .getOrCreate()
)
register_spark_views(spark_c)
n_sub_in = spark_c.sql("SELECT COUNT(*) AS c FROM obisFish WHERE year IN (2022, 2023)").collect()[0]["c"]
sql_sub = SQL_LAT_M012.format(year_filter="AND year IN (2022, 2023)")

# 1. Apache Spark (local[4]) — dung cung thao tac .toPandas() cho ca cold va warm (cong bang voi DuckDB/pandas)
t0 = time.perf_counter()
df_spark = spark_c.sql(sql_sub).toPandas()
sp_cold = time.perf_counter() - t0

t1 = time.perf_counter()
df_spark = spark_c.sql(sql_sub).toPandas()
sp_warm = time.perf_counter() - t1
sp_peak_gb, _ = get_jvm_ram_gb(spark_c)
spark_c.stop()

df_spark = df_spark.sort_values(["species_id", "hemisphere", "year"]).reset_index(drop=True)

# 2. DuckDB (4 threads - chay y het SQL)
con = duckdb.connect()
con.execute("SET threads = 4")
duck_sql = f"""
    WITH obisFish AS (
        SELECT species_id, CAST(year AS INTEGER) AS year, lat, grid_lat, grid_lon
        FROM read_parquet(
            ['{CLEAN}/obis_fish/year=2022/*.parquet', '{CLEAN}/obis_fish/year=2023/*.parquet'],
            hive_partitioning=true
        )
    ),
    eligibleSp AS (
        SELECT species_id, eligible_lat
        FROM read_parquet('{CLEAN}/eligible_species.parquet/*.parquet')
    ),
    grid AS (
        SELECT grid_lat, grid_lon, hemisphere
        FROM read_parquet('{CLEAN}/grid_regions.parquet/*.parquet')
    ),
    effort AS (
        SELECT grid_lat, grid_lon, year, effort_events
        FROM read_parquet('{CLEAN}/effort_grid_year.parquet/*.parquet')
    ),
    linked AS (
        SELECT
            species_id, hemisphere, year, lat, grid_lat, grid_lon,
            CAST(1.0 AS DOUBLE) / CAST(effort_events AS DOUBLE) AS raw_weight
        FROM obisFish
        JOIN eligibleSp USING (species_id)
        JOIN grid USING (grid_lat, grid_lon)
        JOIN effort USING (grid_lat, grid_lon, year)
        WHERE eligible_lat = true
    ),
    m0_m2 AS (
        SELECT
            species_id, hemisphere, year,
            AVG(ABS(lat)) AS lat_m0,
            SUM(raw_weight * ABS(lat)) / SUM(raw_weight) AS lat_m2
        FROM linked
        GROUP BY species_id, hemisphere, year
    ),
    cell_level AS (
        SELECT
            species_id, hemisphere, year, grid_lat, grid_lon,
            AVG(ABS(lat)) AS cell_lat
        FROM linked
        GROUP BY species_id, hemisphere, year, grid_lat, grid_lon
    ),
    m1 AS (
        SELECT species_id, hemisphere, year, AVG(cell_lat) AS lat_m1
        FROM cell_level
        GROUP BY species_id, hemisphere, year
    )
    SELECT species_id, hemisphere, year, lat_m0, lat_m1, lat_m2
    FROM m0_m2
    JOIN m1 USING (species_id, hemisphere, year)
    ORDER BY species_id, hemisphere, year
"""

t0 = time.perf_counter()
df_duck = con.execute(duck_sql).df()
duck_cold = time.perf_counter() - t0

t1 = time.perf_counter()
df_duck = con.execute(duck_sql).df()
duck_warm = time.perf_counter() - t1
duck_peak_gb = read_proc_ram_gb("self", "VmHWM:")
con.close()


# 3. pandas (in-memory single-process)
def run_pandas_subset() -> pd.DataFrame:
    fish_parts = []
    for yr in (2022, 2023):
        p_files = sorted(p for p in (CLEAN / "obis_fish" / f"year={yr}").glob("*.parquet") if not p.name.startswith("."))
        part = pd.concat(
            [pd.read_parquet(p, columns=["species_id", "lat", "grid_lat", "grid_lon"]) for p in p_files],
            ignore_index=True,
        )
        part["year"] = np.int32(yr)
        fish_parts.append(part)
    fish_pd = pd.concat(fish_parts, ignore_index=True)

    elig_files = sorted(p for p in (CLEAN / "eligible_species.parquet").glob("*.parquet") if not p.name.startswith("."))
    elig_pd = pd.concat([pd.read_parquet(p, columns=["species_id", "eligible_lat"]) for p in elig_files], ignore_index=True)
    elig_ids = elig_pd.loc[elig_pd["eligible_lat"] == True, ["species_id"]]  # noqa: E712

    grid_files = sorted(p for p in (CLEAN / "grid_regions.parquet").glob("*.parquet") if not p.name.startswith("."))
    grid_pd = pd.concat([pd.read_parquet(p, columns=["grid_lat", "grid_lon", "hemisphere"]) for p in grid_files], ignore_index=True)

    eff_files = sorted(p for p in (CLEAN / "effort_grid_year.parquet").glob("*.parquet") if not p.name.startswith("."))
    eff_pd = pd.concat([pd.read_parquet(p, columns=["grid_lat", "grid_lon", "year", "effort_events"]) for p in eff_files], ignore_index=True)
    eff_pd = eff_pd[eff_pd["year"].isin([2022, 2023])]

    linked = (
        fish_pd.merge(elig_ids, on="species_id", how="inner")
        .merge(grid_pd, on=["grid_lat", "grid_lon"], how="inner")
        .merge(eff_pd, on=["grid_lat", "grid_lon", "year"], how="inner")
    )
    linked["abs_lat"] = linked["lat"].abs().astype(np.float64)
    linked["w"] = 1.0 / linked["effort_events"].astype(np.float64)
    linked["w_lat"] = linked["w"] * linked["abs_lat"]

    g_m02 = linked.groupby(["species_id", "hemisphere", "year"], as_index=False).agg(
        lat_m0=("abs_lat", "mean"),
        sum_w_lat=("w_lat", "sum"),
        sum_w=("w", "sum"),
    )
    g_m02["lat_m2"] = g_m02["sum_w_lat"] / g_m02["sum_w"]

    cells = linked.groupby(["species_id", "hemisphere", "year", "grid_lat", "grid_lon"], as_index=False).agg(
        cell_lat=("abs_lat", "mean")
    )
    g_m1 = cells.groupby(["species_id", "hemisphere", "year"], as_index=False).agg(lat_m1=("cell_lat", "mean"))

    out = g_m02[["species_id", "hemisphere", "year", "lat_m0", "lat_m2"]].merge(
        g_m1, on=["species_id", "hemisphere", "year"], how="inner"
    )
    return out[["species_id", "hemisphere", "year", "lat_m0", "lat_m1", "lat_m2"]].sort_values(
        ["species_id", "hemisphere", "year"]
    ).reset_index(drop=True)


t0 = time.perf_counter()
df_pandas = run_pandas_subset()
pd_cold = time.perf_counter() - t0

t1 = time.perf_counter()
df_pandas = run_pandas_subset()
pd_warm = time.perf_counter() - t1
pd_peak_gb = read_proc_ram_gb("self", "VmHWM:")


def max_diffs_vs_spark(other: pd.DataFrame) -> tuple[int, float, float, float]:
    a = df_spark.copy()
    b = other.copy()
    for d in (a, b):
        d["species_id"] = d["species_id"].astype(np.int64)
        d["year"] = d["year"].astype(np.int32)
    m = a.merge(b, on=["species_id", "hemisphere", "year"], how="inner", suffixes=("_sp", "_ot"))
    d0 = float(np.max(np.abs(m["lat_m0_sp"] - m["lat_m0_ot"])))
    d1 = float(np.max(np.abs(m["lat_m1_sp"] - m["lat_m1_ot"])))
    d2 = float(np.max(np.abs(m["lat_m2_sp"] - m["lat_m2_ot"])))
    return len(m), d0, d1, d2


n_match_duck, d0_duck, d1_duck, d2_duck = max_diffs_vs_spark(df_duck)
n_match_pd, d0_pd, d1_pd, d2_pd = max_diffs_vs_spark(df_pandas)

tool_rows = [
    {
        "tool": "Apache Spark (local[4])",
        "subset": "2022-2023",
        "n_input_rows": n_sub_in,
        "n_output_rows": len(df_spark),
        "cold_sec": round(sp_cold, 2),
        "warm_sec": round(sp_warm, 2),
        "peak_ram_gb": round(sp_peak_gb, 2),
        "matched_rows_vs_spark": len(df_spark),
        "max_abs_diff_lat_m0": 0.0,
        "max_abs_diff_lat_m1": 0.0,
        "max_abs_diff_lat_m2": 0.0,
    },
    {
        "tool": "DuckDB (4 threads)",
        "subset": "2022-2023",
        "n_input_rows": n_sub_in,
        "n_output_rows": len(df_duck),
        "cold_sec": round(duck_cold, 2),
        "warm_sec": round(duck_warm, 2),
        "peak_ram_gb": round(duck_peak_gb, 2),
        "matched_rows_vs_spark": n_match_duck,
        "max_abs_diff_lat_m0": d0_duck,
        "max_abs_diff_lat_m1": d1_duck,
        "max_abs_diff_lat_m2": d2_duck,
    },
    {
        "tool": "pandas (in-memory)",
        "subset": "2022-2023",
        "n_input_rows": n_sub_in,
        "n_output_rows": len(df_pandas),
        "cold_sec": round(pd_cold, 2),
        "warm_sec": round(pd_warm, 2),
        "peak_ram_gb": round(pd_peak_gb, 2),
        "matched_rows_vs_spark": n_match_pd,
        "max_abs_diff_lat_m0": d0_pd,
        "max_abs_diff_lat_m1": d1_pd,
        "max_abs_diff_lat_m2": d2_pd,
    },
]
save_csv(tool_rows, OUT / "b1_tool_comparison.csv")

for r in tool_rows:
    print(
        f"  {r['tool']:24s} | out={r['n_output_rows']:,} | cold={r['cold_sec']:.2f}s | warm={r['warm_sec']:.2f}s "
        f"| ram={r['peak_ram_gb']:.2f} GB | max_diff=({r['max_abs_diff_lat_m0']:.2e}, {r['max_abs_diff_lat_m1']:.2e}, {r['max_abs_diff_lat_m2']:.2e})"
    )


def eval_full_metrics_spark(spark_session: SparkSession, sql_query: str) -> int:
    """Ep Spark tinh day du ca 3 cot lat_m0/m1/m2 (tranh Catalyst luoc cot khi chi goi .count())."""
    row = spark_session.sql(sql_query).selectExpr(
        "COUNT(*) AS n_out",
        "SUM(lat_m0) AS s0",
        "SUM(lat_m1) AS s1",
        "SUM(lat_m2) AS s2",
    ).collect()[0]
    return int(row["n_out"])


# ==============================================================================
# PHAN (a): STRONG SCALING - SPARK 1 / 2 / 4 / 8 LUONG (COLD vs WARM)
# ==============================================================================
print("\n=== B1(a): SPARK SCALING 1 / 2 / 4 / 8 CORES (43.8M rows) ===")
scaling_rows = []
sql_full = SQL_LAT_M012.format(year_filter="")

for cores in [1, 2, 4, 8]:
    spark = (
        SparkSession.builder
        .appName(f"B1a_Cores_{cores}")
        .master(f"local[{cores}]")
        .config("spark.driver.memory", "8g")
        .config("spark.sql.shuffle.partitions", "64")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
    register_spark_views(spark)

    t0 = time.perf_counter()
    n_out = eval_full_metrics_spark(spark, sql_full)
    cold_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    n_out = eval_full_metrics_spark(spark, sql_full)
    warm_sec = time.perf_counter() - t1

    peak_gb, curr_gb = get_jvm_ram_gb(spark)
    spark.stop()

    scaling_rows.append({
        "cores": cores,
        "cold_sec": round(cold_sec, 2),
        "warm_sec": round(warm_sec, 2),
        "n_output_rows": n_out,
        "jvm_peak_ram_gb": round(peak_gb, 2),
        "jvm_rss_ram_gb": round(curr_gb, 2),
    })
    print(f"  cores={cores} | cold={cold_sec:.2f}s | warm={warm_sec:.2f}s | jvm_peak={peak_gb:.2f} GB | n_out={n_out:,}")

for r in scaling_rows:
    r["speedup_cold"] = round(scaling_rows[0]["cold_sec"] / r["cold_sec"], 2)
    r["speedup_warm"] = round(scaling_rows[0]["warm_sec"] / r["warm_sec"], 2)

save_csv(scaling_rows, OUT / "b1_spark_scaling.csv")


# ==============================================================================
# PHAN (b): DATA SCALING - QUY MO DAU VAO (NHO -> TRUNG BINH -> TOAN BO, local[4])
# ==============================================================================
print("\n=== B1(b): DATA SIZE SCALING (local[4]) ===")
spark = (
    SparkSession.builder
    .appName("B1b_Data_Scaling")
    .master("local[4]")
    .config("spark.driver.memory", "8g")
    .config("spark.sql.shuffle.partitions", "64")
    .config("spark.sql.session.timeZone", "UTC")
    .getOrCreate()
)
register_spark_views(spark)

slices = [
    ("small_4yr_2021_2024", 2021, 2024),
    ("medium_16yr_2009_2024", 2009, 2024),
    ("full_32yr_1993_2024", 1993, 2024),
]
data_scale_rows = []

for name, y_min, y_max in slices:
    n_in = spark.sql(f"SELECT COUNT(*) AS c FROM obisFish WHERE year BETWEEN {y_min} AND {y_max}").collect()[0]["c"]
    q = SQL_LAT_M012.format(year_filter=f"AND year BETWEEN {y_min} AND {y_max}")

    t0 = time.perf_counter()
    n_out = eval_full_metrics_spark(spark, q)
    cold_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    n_out = eval_full_metrics_spark(spark, q)
    warm_sec = time.perf_counter() - t1

    peak_gb, curr_gb = get_jvm_ram_gb(spark)
    data_scale_rows.append({
        "dataset_slice": name,
        "year_min": y_min,
        "year_max": y_max,
        "n_input_rows": n_in,
        "n_output_rows": n_out,
        "cold_sec": round(cold_sec, 2),
        "warm_sec": round(warm_sec, 2),
        "throughput_rows_per_sec_warm": int(round(n_in / warm_sec)),
        "jvm_peak_ram_gb": round(peak_gb, 2),
    })
    print(f"  {name:24s} | in={n_in:>10,} | cold={cold_sec:.2f}s | warm={warm_sec:.2f}s | {int(n_in/warm_sec):>10,} rows/s")

spark.stop()
save_csv(data_scale_rows, OUT / "b1_data_scaling.csv")

meta = {
    "script": "scripts/4_experiments/d_b1_sparkEfficiencyMeasure.py",
    "hardware": get_hardware_info(),
    "outputs": [
        "data/outputs/b1_spark_scaling.csv",
        "data/outputs/b1_data_scaling.csv",
        "data/outputs/b1_tool_comparison.csv",
    ],
}
(OUT / "b1_run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print("\nDa luu du b1_spark_scaling.csv, b1_data_scaling.csv, b1_tool_comparison.csv va b1_run_meta.json!")
