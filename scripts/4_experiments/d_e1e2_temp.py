from pyspark.sql import SparkSession
import csv


spark = (
    SparkSession.builder
    .master("local[4]")
    .config("spark.driver.memory", "12g")
    .getOrCreate()
)


annualTemp = spark.read.option("pathGlobFilter", "*.parquet").parquet(
    "data/outputs/nd3_annual_temp.parquet"
)
annualTemp.createOrReplaceTempView("annualTemp")

fixedBase = spark.read.option("pathGlobFilter", "*.parquet").parquet(
    "data/outputs/nd3_annual_fixed_baseline_temp.parquet"
)
fixedBase.createOrReplaceTempView("fixedBase")


tempTrends = spark.sql("""
    SELECT species_id, hemisphere, COUNT(*) AS n_years,
        -- Toc do thay doi nhiet do (c/thap ky)
            regr_slope(temp_m0, year) * 10 AS slope_m0_cPerDecade,
            regr_slope(temp_m1, year) * 10 AS slope_m1_cPerDecade,
            regr_slope(temp_m2, year) * 10 AS slope_m2_cPerDecade,
            regr_slope(temp_m2_cap05, year) * 10 AS slope_m2capAt05_cPerDecade,
            regr_slope(fixed_baseline_temp, year) * 10 AS slope_base_cPerDecade

    FROM annualTemp
    JOIN fixedBase USING (species_id, hemisphere, year)

    GROUP BY species_id, hemisphere
    HAVING COUNT(*) >= 15
        AND COUNT(*) FILTER (WHERE year BETWEEN 1993 AND 2008) >= 5
        AND COUNT(*) FILTER (WHERE year BETWEEN 2009 AND 2024) >= 5
""")



tempTrends.createOrReplaceTempView("tempTrends")

print("So chuoi (species, hemisphere) dat chuan nhiet do: ", tempTrends.count())
tempTrends.orderBy("species_id", "hemisphere").show(10)


spark.sql("""
    SELECT
        --Tong so chuoi
        COUNT(*) AS n_row, 

        --Trung vi (c/thap ky) toan cau
        percentile_approx(slope_m0_cPerDecade, 0.5) AS m0_cPerDecade,
        percentile_approx(slope_m1_cPerDecade, 0.5) AS m1_cPerDecade,
        percentile_approx(slope_m2_cPerDecade, 0.5) AS m2_cPerDecade,
        percentile_approx(slope_m2capAt05_cPerDecade, 0.5) AS m2capAt05_cPerDecade,
        percentile_approx(slope_base_cPerDecade, 0.5) AS base_cPerDecade,

        --Ty le (%) am len
        ROUND(COUNT(*) FILTER (WHERE slope_m0_cPerDecade > 0) * 100 / COUNT(*), 2) AS pct_warming_m0,
        ROUND(COUNT(*) FILTER (WHERE slope_m1_cPerDecade > 0) * 100 / COUNT(*), 2) AS pct_warming_m1,
        ROUND(COUNT(*) FILTER (WHERE slope_m2_cPerDecade > 0) * 100 / COUNT(*), 2) AS pct_warming_m2,
        ROUND(COUNT(*) FILTER (WHERE slope_base_cPerDecade > 0) * 100 / COUNT(*), 2) AS pct_warming_base,

        --E1: Ty le (%) dao chieu nhiet do so voi M0, chenh lech trung vi (c/thap ky)
        ROUND(COUNT(*) FILTER (WHERE slope_m0_cPerDecade * slope_m1_cPerDecade < 0) * 100.0 / COUNT(*), 2) AS pct_rev_m1,
        ROUND(COUNT(*) FILTER (WHERE slope_m0_cPerDecade * slope_m2_cPerDecade < 0) * 100.0 / COUNT(*), 2) AS pct_rev_m2,
        ROUND(COUNT(*) FILTER (WHERE slope_m0_cPerDecade * slope_m2capAt05_cPerDecade < 0) * 100.0 / COUNT(*), 2) AS pct_rev_m2cap05,
        percentile_approx(ABS(slope_m1_cPerDecade - slope_m0_cPerDecade), 0.5) AS med_abs_diff_m1,
        percentile_approx(ABS(slope_m2_cPerDecade - slope_m0_cPerDecade), 0.5) AS med_abs_diff_m2,

        -- E2: Hieu Delta T = (quan sat - nen co dinh)
        -- Dau "-" = loai am len cham hon vung bien cũ (di chuyen giup NE bot nong len)
        percentile_approx(slope_m0_cPerDecade - slope_base_cPerDecade, 0.5) AS med_delta_m0,
        percentile_approx(slope_m1_cPerDecade - slope_base_cPerDecade, 0.5) AS med_delta_m1,
        percentile_approx(slope_m2_cPerDecade - slope_base_cPerDecade, 0.5) AS med_delta_m2,
        percentile_approx(slope_m2capAt05_cPerDecade - slope_base_cPerDecade, 0.5) AS med_delta_m2cap05,
        
        -- Ty le (%) loài "né" được sự nóng lên ở khu vực cũ 
        ROUND(COUNT(*) FILTER (WHERE slope_m0_cPerDecade < slope_base_cPerDecade) * 100.0 / COUNT(*), 2) AS pct_buffered_m0,
        ROUND(COUNT(*) FILTER (WHERE slope_m1_cPerDecade < slope_base_cPerDecade) * 100.0 / COUNT(*), 2) AS pct_buffered_m1,
        ROUND(COUNT(*) FILTER (WHERE slope_m2_cPerDecade < slope_base_cPerDecade) * 100.0 / COUNT(*), 2) AS pct_buffered_m2
    FROM tempTrends
""").show(vertical = True)


rows = [r.asDict() for r in tempTrends.orderBy("species_id", "hemisphere").collect()]
with open("data/outputs/e1_temp_trends.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)


spark.stop()