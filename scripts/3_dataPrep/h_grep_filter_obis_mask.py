"""Filter global GREP (1993-2024, 0-2000m) by OBIS marine fish 3D mask using PySpark.

3D GREP masking pipeline:
1. Reads `data/clean/obis_fish/` and filters:
   `month_valid = true AND depth_clean_ok = true AND depth_m >= 0 AND depth_m <= 2000`
2. Wraps `grid_lon = +180.0` to `-180.0` to match GREP longitude domain `[-180.0, 179.75]`.
3. Snaps each `depth_m` to the exact nearest GREP NEMO depth level (`54` levels in `0-2000 m`)
   using exact midpoint boundaries in Spark SQL (pure JVM, zero Python UDF overhead).
4. Builds the unique 3D spatial-depth mask `(grid_lat, grid_lon, depth_level_m)`.
5. Broadcast-joins this 3D mask against `data/clean/grep/grep_clean.parquet/year=YYYY/`
   year-by-year (`1993..2024`), preserving ALL 32 years x 12 months (= 384 months) for RQ3
   fixed-baseline thermal trends, and writes compact yearly Parquet (`float32` temperatures)
   to `data/clean/grep_obis_3d/year=YYYY/`.
6. Also audits masked (land / below-seafloor) cells via `grep_static_mask_0_2000m.parquet`
   and saves full provenance to `data/metadata/grep_obis_3d_audit.json`.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

from pyspark.sql import SparkSession, functions as F


def build_nearest_depth_expr(col_name: str, levels: list[float]):
    """Build exact nearest-neighbor Spark Column expression using consecutive midpoints."""
    expr = None
    for i in range(len(levels) - 1):
        mid = 0.5 * (levels[i] + levels[i + 1])
        cond = F.col(col_name) < F.lit(mid)
        if expr is None:
            expr = F.when(cond, F.lit(float(levels[i])))
        else:
            expr = expr.when(cond, F.lit(float(levels[i])))
    return expr.otherwise(F.lit(float(levels[-1]))).cast("double")


def main() -> None:
    t_total = time.perf_counter()
    repo_root = Path(__file__).resolve().parents[2]

    cfg = json.loads((repo_root / "configuration/project.json").read_text(encoding="utf-8"))
    specs = json.loads((repo_root / "data/metadata/grep_catalogue_specs.json").read_text(encoding="utf-8"))

    start_year, end_year = int(cfg["analysis_years"][0]), int(cfg["analysis_years"][1])
    max_depth_m = float(cfg["grep"]["max_depth_m"])
    grep_depths = sorted(float(d) for d in specs["depth_levels_m"]["values_m"] if float(d) <= max_depth_m)
    print(f"[CONFIG] years={start_year}-{end_year}, max_depth_m={max_depth_m}, n_grep_depths={len(grep_depths)}")

    obis_fish_dir = repo_root / "data/clean/obis_fish"
    grep_full_dir = repo_root / "data/clean/grep/grep_clean.parquet"
    static_mask_path = repo_root / "data/clean/grep/grep_static_mask_0_2000m.parquet"
    out_dir = repo_root / "data/clean/grep_obis_3d"
    mask_out_path = repo_root / "data/clean/grep_obis_3d_mask.parquet"
    mask_status_out_path = repo_root / "data/clean/grep_obis_3d_mask_status.parquet"
    audit_path = repo_root / "data/metadata/grep_obis_3d_audit.json"

    spark = (
        SparkSession.builder
        .appName("MRS-GREP-Filter-OBIS-3D-Mask")
        .master("local[4]")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", "32")
        .getOrCreate()
    )

    try:
        # 1. Build 3D (grid_lat, grid_lon, depth_level_m) mask from obis_fish
        t0 = time.perf_counter()
        obis = spark.read.option("pathGlobFilter", "*.parquet").parquet(str(obis_fish_dir))
        obis_3d_valid = obis.where(
            f"month_valid = true AND depth_clean_ok = true AND depth_m >= 0 AND depth_m <= {max_depth_m}"
        )

        # Wrap +180.0 longitude to -180.0 to match GREP [-180.0, 179.75]
        obis_mapped = (
            obis_3d_valid
            .withColumn("grid_lat", F.col("grid_lat").cast("double"))
            .withColumn(
                "grid_lon",
                F.when(F.col("grid_lon") == F.lit(180.0), F.lit(-180.0))
                .otherwise(F.col("grid_lon"))
                .cast("double"),
            )
            .withColumn("depth_level_m", build_nearest_depth_expr("depth_m", grep_depths))
        )

        n_obis_3d_rows = obis_mapped.count()
        n_lon_wrapped = obis_3d_valid.where("grid_lon = 180.0").count()

        mask_3d = (
            obis_mapped
            .select("grid_lat", "grid_lon", "depth_level_m")
            .distinct()
            .cache()
        )
        n_mask_3d = mask_3d.count()
        n_mask_2d = mask_3d.select("grid_lat", "grid_lon").distinct().count()
        n_mask_depths = mask_3d.select("depth_level_m").distinct().count()

        print(
            f"[MASK 3D] obis_3d_rows={n_obis_3d_rows:,} (lon_180_wrapped={n_lon_wrapped:,}) | "
            f"distinct_2d_cells={n_mask_2d:,} | distinct_depths={n_mask_depths} | "
            f"distinct_3d_cells={n_mask_3d:,} ({time.perf_counter() - t0:.1f}s)"
        )

        # Save the 3D mask table itself
        mask_3d.coalesce(1).write.mode("overwrite").parquet(str(mask_out_path))

        # 2. Cross-check 3D mask against GREP static 3D ocean/land mask (for unmatched_reason audit)
        mask_status_summary = {}
        if static_mask_path.exists():
            static_mask = spark.read.parquet(str(static_mask_path))
            mask_with_status = (
                mask_3d.join(static_mask, on=["grid_lat", "grid_lon", "depth_level_m"], how="left")
                .withColumn(
                    "status",
                    F.coalesce(F.col("status"), F.lit("out_of_grep_domain")),
                )
                .withColumn(
                    "unmatched_reason",
                    F.coalesce(F.col("unmatched_reason"), F.lit("outside_grep_lat_domain")),
                )
            )
            mask_with_status.coalesce(1).write.mode("overwrite").parquet(str(mask_status_out_path))
            for r in (
                mask_with_status.groupBy("status", "unmatched_reason")
                .count()
                .orderBy("status")
                .collect()
            ):
                key = f"{r['status']}:{r['unmatched_reason'] or 'none'}"
                mask_status_summary[key] = int(r["count"])
            print("[MASK STATUS vs GREP]", mask_status_summary)

        # 3. Filter global GREP year-by-year via broadcast join (keeps ALL 32 years x 12 months for RQ3!)
        b_mask = F.broadcast(mask_3d)
        per_year_stats = []
        total_out_rows = 0

        for year in range(start_year, end_year + 1):
            ty = time.perf_counter()
            in_year_dir = grep_full_dir / f"year={year}"
            out_year_dir = out_dir / f"year={year}"

            if (out_year_dir / "_SUCCESS").exists():
                y_rows = spark.read.parquet(str(out_year_dir)).count()
                y_bytes = sum(f.stat().st_size for f in out_year_dir.glob("*.parquet"))
                total_out_rows += y_rows
                per_year_stats.append(
                    {
                        "year": year,
                        "rows": int(y_rows),
                        "parquet_bytes": int(y_bytes),
                        "elapsed_seconds": 0.0,
                    }
                )
                print(
                    f"[SKIP YEAR {year}] rows={y_rows:,} | size={y_bytes / (1024**2):.2f} MB",
                    flush=True,
                )
                continue

            gdf = spark.read.parquet(str(in_year_dir))
            filtered = (
                gdf.join(b_mask, on=["grid_lat", "grid_lon", "depth_level_m"], how="inner")
                .select(
                    F.col("grid_lat").cast("double"),
                    F.col("grid_lon").cast("double"),
                    F.col("month").cast("int"),
                    F.col("depth_level_m").cast("double"),
                    F.col("thetao_mean").cast("float"),
                    F.col("thetao_std").cast("float"),
                )
            )

            # Use repartition(1) so all 4 CPU cores read & broadcast-filter in parallel
            filtered.repartition(1).write.mode("overwrite").option("compression", "zstd").parquet(
                str(out_year_dir)
            )

            # Fast read-back count & size check
            y_rows = spark.read.parquet(str(out_year_dir)).count()
            y_bytes = sum(f.stat().st_size for f in out_year_dir.glob("*.parquet"))
            total_out_rows += y_rows
            elapsed_y = round(time.perf_counter() - ty, 2)
            per_year_stats.append(
                {
                    "year": year,
                    "rows": int(y_rows),
                    "parquet_bytes": int(y_bytes),
                    "elapsed_seconds": elapsed_y,
                }
            )
            print(
                f"[YEAR {year}] rows={y_rows:,} | size={y_bytes / (1024**2):.2f} MB | {elapsed_y}s",
                flush=True,
            )

        # 4. Verify reading the entire Hive-partitioned output & zero duplicate keys on sample year
        full_filtered = spark.read.parquet(str(out_dir))
        y2024 = full_filtered.where("year = 2024")
        n_2024 = y2024.count()
        n_2024_distinct = (
            y2024.select("grid_lat", "grid_lon", "year", "month", "depth_level_m").distinct().count()
        )
        dup_2024 = n_2024 - n_2024_distinct
        if dup_2024 != 0:
            raise RuntimeError(f"Duplicate keys detected in filtered year=2024: {dup_2024}")

        total_bytes = sum(s["parquet_bytes"] for s in per_year_stats)
        audit = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_obis_fish": str(obis_fish_dir),
            "source_grep_full": str(grep_full_dir),
            "output_dir": str(out_dir),
            "mask_3d_parquet": str(mask_out_path),
            "mask_3d_status_parquet": str(mask_status_out_path),
            "year_range": [start_year, end_year],
            "n_years": len(per_year_stats),
            "months_per_year": 12,
            "max_depth_m": max_depth_m,
            "n_grep_depth_levels": len(grep_depths),
            "obis_3d_filtered_rows": int(n_obis_3d_rows),
            "obis_lon_180_wrapped_rows": int(n_lon_wrapped),
            "mask_distinct_2d_cells": int(n_mask_2d),
            "mask_distinct_depths": int(n_mask_depths),
            "mask_distinct_3d_cells": int(n_mask_3d),
            "mask_vs_grep_static_status": mask_status_summary,
            "total_filtered_rows": int(total_out_rows),
            "total_parquet_bytes": int(total_bytes),
            "total_parquet_gb": round(total_bytes / (1024**3), 3),
            "duplicate_keys_checked_year_2024": int(dup_2024),
            "elapsed_total_seconds": round(time.perf_counter() - t_total, 2),
            "years": per_year_stats,
        }
        audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"[ALL DONE] 32 years filtered -> {total_out_rows:,} rows | "
            f"{total_bytes / (1024**3):.2f} GB | dup_2024={dup_2024} | "
            f"total_elapsed={audit['elapsed_total_seconds']}s"
        )
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
