"""Shared Apache Spark configuration for Marine Range Shifts Analysis.

Default settings target Machine B (16 GB RAM, WSL2 8 GB -> local[4], 4g driver).
Override via environment variables (SPARK_MASTER, SPARK_DRIVER_MEMORY) or
function arguments (e.g., Machine A: local[8], 12g).
"""

from __future__ import annotations

import os
from pyspark.sql import SparkSession


def build_spark(
    app_name: str,
    master: str | None = None,
    driver_memory: str | None = None,
    shuffle_partitions: int = 16,
) -> SparkSession:
    """Create a UTC-configured local SparkSession with Snappy Parquet output."""
    resolved_master = master or os.environ.get("SPARK_MASTER", "local[4]")
    resolved_memory = driver_memory or os.environ.get("SPARK_DRIVER_MEMORY", "4g")

    spark = (
        SparkSession.builder.appName(app_name)
        .master(resolved_master)
        .config("spark.driver.memory", resolved_memory)
        .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.parquet.compression.codec", "snappy")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark
