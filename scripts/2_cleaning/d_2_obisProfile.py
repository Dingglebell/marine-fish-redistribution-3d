import json
import time
from pathlib import Path
from pyspark.sql import SparkSession, functions as F

t0 = time.perf_counter()

spark = (
    SparkSession.builder
    .appName("OBIS_Global_Profile")
    .master("local[4]")
    .config("spark.driver.memory", "8g")
    .config("spark.sql.session.timeZone", "UTC")
    .getOrCreate()
)

clean = spark.read.parquet("data/clean/obis")

# 1. Gắn thêm cờ chất lượng trên tập sạch 1993–2024 (đã loại dropped = true)
flagged = (
    clean
    .withColumn("ok_present", F.expr("absence IS NOT TRUE"))
    .withColumn("ok_species", F.expr("ok_present AND marine = true AND species_id IS NOT NULL"))
    .withColumn("ok_coord", F.expr("ok_species AND lat BETWEEN -90 AND 90 AND lon BETWEEN -180 AND 180"))
    .withColumn("ok_month", F.expr("ok_coord AND month_valid = true"))
    .withColumn("ok_depth", F.expr("ok_coord AND depth_valid = true"))
)

# 2. Thống kê một số chỉ số chất lượng trên giai đoạn 1993–2024
funnel_df = spark.sql("""
    SELECT
        COUNT(*) AS n_clean_1993_2024,
        COUNT(*) FILTER (WHERE absence = true) AS n_absent_1993_2024,
        COUNT(*) FILTER (WHERE ok_present) AS n_present_1993_2024,
        COUNT(*) FILTER (WHERE ok_species) AS n_marine_species,
        COUNT(*) FILTER (WHERE ok_coord) AS n_valid_coord,
        COUNT(*) FILTER (WHERE ok_month) AS n_valid_month,
        COUNT(*) FILTER (WHERE ok_depth) AS n_valid_depth,
        COUNT(*) FILTER (WHERE ok_month AND ok_depth) AS n_valid_both
    FROM {t}
""", t=flagged)

funnel_row = funnel_df.collect()[0].asDict()
print("=== THỐNG KÊ OBIS SẠCH (1993–2024) ===")
for k, v in funnel_row.items():
    print(f"{k:22s}: {v:,}")

out_dir = Path("data/outputs")
out_dir.mkdir(parents=True, exist_ok=True)
with open(out_dir / "obis_clean_profile.json", "w") as f:
    json.dump(funnel_row, f, indent=2)

# 3. Thống kê Top 25 lớp phân loại (class) trên tập ok_coord để chốt nhóm cá biển
class_df = spark.sql("""
    SELECT
        class,
        COUNT(*) AS n_rows,
        COUNT(DISTINCT species_id) AS n_species,
        COUNT(*) FILTER (WHERE month_valid = true) AS n_valid_month,
        COUNT(*) FILTER (WHERE depth_valid = true) AS n_valid_depth
    FROM {t}
    WHERE ok_coord
    GROUP BY class
    ORDER BY n_rows DESC
""", t=flagged)


print("\n=== TOP 25 LỚP PHÂN LOẠI (CLASS) TOÀN CẦU ===")
class_df.show(25, truncate=False)

#4. 
# Lưu bảng class ra CSV bằng Python (không dùng pandas)
import csv
class_rows = [r.asDict() for r in class_df.collect()]
with open(out_dir / "obis_class_summary.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["class", "n_rows", "n_species", "n_valid_month", "n_valid_depth"])
    writer.writeheader()
    writer.writerows(class_rows)


print(f"\nHoàn tất trong {time.perf_counter() - t0:.1f} giây")
spark.stop()