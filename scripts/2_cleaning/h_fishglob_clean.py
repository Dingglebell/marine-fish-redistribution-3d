"""Standardize FISHGLOB v2.0.1 into clean Parquet tables using PySpark.

Outputs:
1. data/clean/fishglob/catch.parquet  (partitioned by survey)
2. data/clean/fishglob/hauls.parquet         (unique survey x haul_id for true surveyed absences)
3. data/metadata/fishglob_clean_audit.json   (provenance, MD5 verification, QA audit)
4. data/metadata/fishglob_survey_year_counts.csv (coverage by survey and year)

Non-destructive rules:
- Verifies ZIP MD5 against Zenodo v2.0.1 (f5810be6ff573cb955fff75a3d6ff76d).
- Preserves missing values (NULL) and all 6 quality flags (flag_trimming_*, flag_taxa).
- Does NOT drop flagged rows or treat num == 0 blindly as absence (checks CPUA/wgt too).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from pyspark.sql import functions as F, types as T

sys.path.insert(0, str(Path(__file__).resolve().parent))
from h_spark_config import build_spark

EXPECTED_ZIP_MD5 = "f5810be6ff573cb955fff75a3d6ff76d"

FISHGLOB_STD_SCHEMA = T.StructType(
    [
        T.StructField("survey", T.StringType(), True),
        T.StructField("source", T.StringType(), True),
        T.StructField("timestamp", T.StringType(), True),
        T.StructField("haul_id", T.StringType(), True),
        T.StructField("country", T.StringType(), True),
        T.StructField("sub_area", T.StringType(), True),
        T.StructField("continent", T.StringType(), True),
        T.StructField("stat_rec", T.StringType(), True),
        T.StructField("station", T.StringType(), True),
        T.StructField("stratum", T.StringType(), True),
        T.StructField("year", T.IntegerType(), True),
        T.StructField("month", T.IntegerType(), True),
        T.StructField("day", T.IntegerType(), True),
        T.StructField("quarter", T.IntegerType(), True),
        T.StructField("season", T.StringType(), True),
        T.StructField("latitude", T.DoubleType(), True),
        T.StructField("longitude", T.DoubleType(), True),
        T.StructField("haul_dur", T.DoubleType(), True),
        T.StructField("area_swept", T.DoubleType(), True),
        T.StructField("gear", T.StringType(), True),
        T.StructField("depth", T.DoubleType(), True),
        T.StructField("sbt", T.DoubleType(), True),
        T.StructField("sst", T.DoubleType(), True),
        T.StructField("num", T.DoubleType(), True),
        T.StructField("num_cpue", T.DoubleType(), True),
        T.StructField("num_cpua", T.DoubleType(), True),
        T.StructField("wgt", T.DoubleType(), True),
        T.StructField("wgt_cpue", T.DoubleType(), True),
        T.StructField("wgt_cpua", T.DoubleType(), True),
        T.StructField("verbatim_name", T.StringType(), True),
        T.StructField("verbatim_aphia_id", T.StringType(), True),
        T.StructField("accepted_name", T.StringType(), True),
        T.StructField("aphia_id", T.LongType(), True),
        T.StructField("SpecCode", T.StringType(), True),
        T.StructField("kingdom", T.StringType(), True),
        T.StructField("phylum", T.StringType(), True),
        T.StructField("class", T.StringType(), True),
        T.StructField("order", T.StringType(), True),
        T.StructField("family", T.StringType(), True),
        T.StructField("genus", T.StringType(), True),
        T.StructField("rank", T.StringType(), True),
        T.StructField("survey_unit", T.StringType(), True),
        T.StructField("flag_trimming_hex7_0", T.StringType(), True),
        T.StructField("flag_trimming_hex7_2", T.StringType(), True),
        T.StructField("flag_trimming_hex8_0", T.StringType(), True),
        T.StructField("flag_trimming_hex8_2", T.StringType(), True),
        T.StructField("flag_trimming_2", T.StringType(), True),
        T.StructField("flag_taxa", T.StringType(), True),
    ]
)


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_fishglob_clean(
    repo_root: Path,
    skip_md5: bool = False,
) -> dict:
    zip_path = repo_root / "data/raw/fishglob/FishGlob_data-v2.0.1.zip"
    csv_path = (
        repo_root
        / "data/raw/fishglob/extracted_v2.0.1/AquaAuma-FishGlob_data-508ea5f"
        / "outputs/Compiled_data/FishGlob_public_std_clean.csv.gz"
    )
    out_dir = repo_root / "data/clean/fishglob"
    obs_out = out_dir / "catch.parquet"
    hauls_out = out_dir / "hauls.parquet"
    meta_dir = repo_root / "data/metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not csv_path.exists():
        raise FileNotFoundError(f"Missing compiled FISHGLOB CSV: {csv_path}")

    zip_md5 = None
    md5_ok = None
    if zip_path.exists() and not skip_md5:
        zip_md5 = md5_file(zip_path)
        md5_ok = zip_md5 == EXPECTED_ZIP_MD5
        if not md5_ok:
            raise ValueError(
                f"FISHGLOB ZIP MD5 mismatch: got {zip_md5}, expected {EXPECTED_ZIP_MD5}"
            )

    spark = build_spark("MRS_FISHGLOB_Clean")
    try:
        raw_df = (
            spark.read.option("header", "true")
            .option("nullValue", "NA")
            .option("emptyValue", "")
            .schema(FISHGLOB_STD_SCHEMA)
            .csv(str(csv_path))
        )

        # Standardize column names to align with DataSpec.md while preserving all source attributes
        obs_df = (
            raw_df.withColumnRenamed("latitude", "lat")
            .withColumnRenamed("longitude", "lon")
            .withColumnRenamed("depth", "depth_m")
            .withColumnRenamed("aphia_id", "aphiaid")
            .withColumn(
                "valid_coord",
                F.col("lat").isNotNull()
                & F.col("lon").isNotNull()
                & (F.col("lat") >= -90.0)
                & (F.col("lat") <= 90.0)
                & (F.col("lon") >= -180.0)
                & (F.col("lon") <= 180.0),
            )
            .withColumn("valid_depth", F.col("depth_m").isNotNull() & (F.col("depth_m") >= 0.0))
            .withColumn(
                "grid_lat",
                F.when(F.col("valid_coord"), F.round(F.col("lat") * 4.0) / 4.0),
            )
            .withColumn(
                "grid_lon",
                F.when(
                    F.col("valid_coord"),
                    F.when(F.round(F.col("lon") * 4.0) / 4.0 == 180.0, F.lit(-180.0))
                    .otherwise(F.round(F.col("lon") * 4.0) / 4.0),
                ),
            )
            .withColumn(
                "in_study_period_1993_2024",
                (F.col("year") >= 1993) & (F.col("year") <= 2024),
            )
            .withColumn(
                "has_positive_abundance",
                (F.coalesce(F.col("num"), F.lit(0.0)) > 0.0)
                | (F.coalesce(F.col("num_cpue"), F.lit(0.0)) > 0.0)
                | (F.coalesce(F.col("num_cpua"), F.lit(0.0)) > 0.0)
                | (F.coalesce(F.col("wgt"), F.lit(0.0)) > 0.0)
                | (F.coalesce(F.col("wgt_cpue"), F.lit(0.0)) > 0.0)
                | (F.coalesce(F.col("wgt_cpua"), F.lit(0.0)) > 0.0),
            )
        ).cache()

        # Write standardized observations partitioned by survey
        (
            obs_df.write.mode("overwrite")
            .partitionBy("survey")
            .parquet(str(obs_out))
        )

        # Build unique haul-level table (survey x haul_id) for true surveyed absences
        hauls_df = (
            obs_df.groupBy("survey", "haul_id")
            .agg(
                F.first("survey_unit", ignorenulls=True).alias("survey_unit"),
                F.first("country", ignorenulls=True).alias("country"),
                F.first("continent", ignorenulls=True).alias("continent"),
                F.first("year", ignorenulls=True).alias("year"),
                F.first("month", ignorenulls=True).alias("month"),
                F.first("day", ignorenulls=True).alias("day"),
                F.first("quarter", ignorenulls=True).alias("quarter"),
                F.first("season", ignorenulls=True).alias("season"),
                F.first("lat", ignorenulls=True).alias("lat"),
                F.first("lon", ignorenulls=True).alias("lon"),
                F.first("grid_lat", ignorenulls=True).alias("grid_lat"),
                F.first("grid_lon", ignorenulls=True).alias("grid_lon"),
                F.first("depth_m", ignorenulls=True).alias("depth_m"),
                F.first("sbt", ignorenulls=True).alias("sbt"),
                F.first("sst", ignorenulls=True).alias("sst"),
                F.first("haul_dur", ignorenulls=True).alias("haul_dur"),
                F.first("area_swept", ignorenulls=True).alias("area_swept"),
                F.first("gear", ignorenulls=True).alias("gear"),
                F.first("in_study_period_1993_2024", ignorenulls=True).alias(
                    "in_study_period_1993_2024"
                ),
                F.first("flag_trimming_hex7_0", ignorenulls=True).alias("flag_trimming_hex7_0"),
                F.first("flag_trimming_hex7_2", ignorenulls=True).alias("flag_trimming_hex7_2"),
                F.first("flag_trimming_hex8_0", ignorenulls=True).alias("flag_trimming_hex8_0"),
                F.first("flag_trimming_hex8_2", ignorenulls=True).alias("flag_trimming_hex8_2"),
                F.first("flag_trimming_2", ignorenulls=True).alias("flag_trimming_2"),
                F.count("*").alias("n_records"),
                F.countDistinct("aphiaid").alias("n_aphiaid_observed"),
            )
        )
        hauls_df.write.mode("overwrite").parquet(str(hauls_out))

        # Re-read Parquet to verify round-trip integrity and compute QA audit
        obs_check = spark.read.parquet(str(obs_out))
        hauls_check = spark.read.parquet(str(hauls_out))

        total_rows = obs_check.count()
        total_hauls = hauls_check.count()
        study_obs = obs_check.filter(F.col("in_study_period_1993_2024"))
        study_rows = study_obs.count()
        study_hauls = hauls_check.filter(F.col("in_study_period_1993_2024")).count()

        year_bounds = obs_check.agg(
            F.min("year").alias("min_year"),
            F.max("year").alias("max_year"),
            F.countDistinct("survey").alias("n_surveys"),
            F.countDistinct("survey_unit").alias("n_survey_units"),
            F.countDistinct("aphiaid").alias("n_aphiaid"),
            F.countDistinct("accepted_name").alias("n_accepted_name"),
        ).collect()[0].asDict()

        study_bounds = study_obs.agg(
            F.min("year").alias("min_year"),
            F.max("year").alias("max_year"),
            F.countDistinct("survey").alias("n_surveys"),
            F.countDistinct("aphiaid").alias("n_aphiaid"),
        ).collect()[0].asDict()

        null_cols = [
            "month",
            "day",
            "lat",
            "lon",
            "depth_m",
            "haul_dur",
            "area_swept",
            "sbt",
            "sst",
            "aphiaid",
            "num",
            "num_cpua",
            "wgt_cpua",
        ]
        null_counts = (
            obs_check.select(
                [F.sum(F.col(c).isNull().cast("long")).alias(c) for c in null_cols]
            )
            .collect()[0]
            .asDict()
        )

        class_counts = {
            (r["class"] or "NULL"): int(r["cnt"])
            for r in obs_check.groupBy("class").agg(F.count("*").alias("cnt")).collect()
        }

        num_zero_total = obs_check.filter(F.col("num") == 0.0).count()
        num_zero_pos_abund = obs_check.filter(
            (F.col("num") == 0.0) & F.col("has_positive_abundance")
        ).count()
        all_zero_abund = obs_check.filter(~F.col("has_positive_abundance")).count()

        # Per-survey, per-year summary CSV
        sy_rows = (
            obs_check.groupBy("survey", "year")
            .agg(
                F.count("*").alias("n_records"),
                F.countDistinct("haul_id").alias("n_hauls"),
                F.countDistinct("aphiaid").alias("n_aphiaid"),
                F.sum(F.col("valid_depth").cast("long")).alias("n_valid_depth"),
                F.sum(F.col("sbt").isNotNull().cast("long")).alias("n_with_sbt"),
            )
            .orderBy("survey", "year")
            .collect()
        )
        sy_csv = meta_dir / "fishglob_survey_year_counts.csv"
        with sy_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(
                ["survey", "year", "n_records", "n_hauls", "n_aphiaid", "n_valid_depth", "n_with_sbt"]
            )
            for r in sy_rows:
                writer.writerow(
                    [
                        r["survey"],
                        r["year"],
                        r["n_records"],
                        r["n_hauls"],
                        r["n_aphiaid"],
                        r["n_valid_depth"],
                        r["n_with_sbt"],
                    ]
                )

        audit = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "pyspark_version": spark.version,
            "source_zip": str(zip_path.name),
            "source_zip_md5": zip_md5,
            "source_zip_md5_verified": md5_ok,
            "expected_zip_md5": EXPECTED_ZIP_MD5,
            "source_csv": str(csv_path.name),
            "outputs": {
                "catch_parquet": "data/clean/fishglob/catch.parquet",
                "hauls_parquet": "data/clean/fishglob/hauls.parquet",
                "survey_year_counts_csv": "data/metadata/fishglob_survey_year_counts.csv",
            },
            "full_dataset": {
                "total_records": int(total_rows),
                "total_unique_hauls": int(total_hauls),
                **year_bounds,
            },
            "study_period_1993_2024": {
                "total_records": int(study_rows),
                "total_unique_hauls": int(study_hauls),
                **study_bounds,
                "note": "FISHGLOB v2.0.1 spans up to 2021 (2022-2024 absent in v2.0.1).",
            },
            "null_counts_full": {k: int(v) for k, v in null_counts.items()},
            "class_counts_full": class_counts,
            "zero_abundance_audit": {
                "num_eq_0_total": int(num_zero_total),
                "num_eq_0_but_other_abundance_positive": int(num_zero_pos_abund),
                "all_abundance_fields_zero_or_null": int(all_zero_abund),
            },
        }

        audit_path = meta_dir / "fishglob_clean_audit.json"
        audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
        obs_df.unpersist()
        return audit
    finally:
        spark.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Standardize FISHGLOB v2.0.1 with PySpark.")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Repository root directory.",
    )
    parser.add_argument("--skip-md5", action="store_true", help="Skip ZIP MD5 verification.")
    args = parser.parse_args()

    audit = run_fishglob_clean(args.repo_root, skip_md5=args.skip_md5)
    print(json.dumps(audit["full_dataset"], indent=2))
    print(json.dumps(audit["study_period_1993_2024"], indent=2))
    print(f"MD5 verified: {audit['source_zip_md5_verified']} ({audit['source_zip_md5']})")


if __name__ == "__main__":
    main()
