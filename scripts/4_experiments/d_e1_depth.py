from pyspark.sql import SparkSession
import csv


spark = (
    SparkSession.builder
    .master("local[4]")
    .config("spark.driver.memory", "12g")
    .getOrCreate()
)



annualDepth = spark.read.option("pathGlobFilter", "*.parquet").parquet(
    "data/outputs/nd3_annual_depth.parquet"
)
annualDepth.createOrReplaceTempView("annualDepth")


depthTrends = spark.sql("""
    SELECT
        species_id,
        hemisphere,
        COUNT(*) AS n_year,

        -- Chi so chinh: Trung vi do sau (m/thap ky, dau + = lan sau hon)
        regr_slope(depth_m0_med, year) * 10 AS slope_m0_med_mPerDecade,
        regr_slope(depth_m1_med, year) * 10 AS slope_m1_med_mPerDecade,
        regr_slope(depth_m2_med, year) * 10 AS slope_m2_med_mPerDecade,

        -- Do nhay: Trung binh do sau (m/thap ky)
        regr_slope(depth_m0_mean, year) * 10 AS slope_m0_mean_mPerDecade,
        regr_slope(depth_m1_mean, year) * 10 AS slope_m1_mean_mPerDecade,
        regr_slope(depth_m2_mean, year) * 10 AS slope_m2_mean_mPerDecade,
        regr_slope(depth_m2_capAtPct05, year) * 10 AS slope_m2capAt05_mean_mPerDecade
    FROM annualDepth
    GROUP BY species_id, hemisphere
    HAVING COUNT(*) >= 15
        AND COUNT(*) FILTER (WHERE year BETWEEN 1993 AND 2008) >= 5
        AND COUNT(*) FILTER (WHERE year BETWEEN 2009 AND 2024) >= 5
""")


depthTrends.createOrReplaceTempView("depthTrends")
print("So chuoi (species, hemisphere) dat chuan do sau:", depthTrends.count())
depthTrends.orderBy("species_id", "hemisphere").show(10)

spark.sql("""
    SELECT
        -- Do doc trung vi toan cau - CHI SO CHINH (median depth, m/thap ky)
        percentile_approx(slope_m0_med_mPerDecade, 0.5) AS m0_med,
        percentile_approx(slope_m1_med_mPerDecade, 0.5) AS m1_med,
        percentile_approx(slope_m2_med_mPerDecade, 0.5) AS m2_med,

        -- Do doc trung vi toan cau - DO NHAY (mean depth, m/thap ky)
        percentile_approx(slope_m0_mean_mPerDecade, 0.5) AS m0_mean,
        percentile_approx(slope_m1_mean_mPerDecade, 0.5) AS m1_mean,
        percentile_approx(slope_m2_mean_mPerDecade, 0.5) AS m2_mean,
        percentile_approx(slope_m2capAt05_mean_mPerDecade, 0.5) AS m2capAt05_mean,

        -- Ty le (%) chuoi lan sau hon (> 0) - chi so chinh
        ROUND(COUNT(*) FILTER (WHERE slope_m0_med_mPerDecade > 0) * 100.0 / COUNT(*), 2) AS pct_deeper_m0_med,
        ROUND(COUNT(*) FILTER (WHERE slope_m1_med_mPerDecade > 0) * 100.0 / COUNT(*), 2) AS pct_deeper_m1_med,
        ROUND(COUNT(*) FILTER (WHERE slope_m2_med_mPerDecade > 0) * 100.0 / COUNT(*), 2) AS pct_deeper_m2_med,

        -- Ty le (%) dao chieu sau hieu chinh (trai dau voi M0) - chi so chinh
        ROUND(COUNT(*) FILTER (WHERE slope_m0_med_mPerDecade * slope_m1_med_mPerDecade < 0) * 100.0 / COUNT(*), 2) AS pct_rev_m1_med,
        ROUND(COUNT(*) FILTER (WHERE slope_m0_med_mPerDecade * slope_m2_med_mPerDecade < 0) * 100.0 / COUNT(*), 2) AS pct_rev_m2_med,

        -- Ty le (%) dao chieu - do nhay mean
        ROUND(COUNT(*) FILTER (WHERE slope_m0_mean_mPerDecade * slope_m1_mean_mPerDecade < 0) * 100.0 / COUNT(*), 2) AS pct_rev_m1_mean,
        ROUND(COUNT(*) FILTER (WHERE slope_m0_mean_mPerDecade * slope_m2_mean_mPerDecade < 0) * 100.0 / COUNT(*), 2) AS pct_rev_m2_mean,
        ROUND(COUNT(*) FILTER (WHERE slope_m0_mean_mPerDecade * slope_m2capAt05_mean_mPerDecade < 0) * 100.0 / COUNT(*), 2) AS pct_rev_m2capAt05_mean,

        -- Muc chenh lech trung vi |Mi - M0| (m/thap ky)
        percentile_approx(ABS(slope_m1_med_mPerDecade - slope_m0_med_mPerDecade), 0.5) AS med_abs_diff_m1_med,
        percentile_approx(ABS(slope_m2_med_mPerDecade - slope_m0_med_mPerDecade), 0.5) AS med_abs_diff_m2_med,
        percentile_approx(ABS(slope_m1_mean_mPerDecade - slope_m0_mean_mPerDecade), 0.5) AS med_abs_diff_m1_mean,
        percentile_approx(ABS(slope_m2_mean_mPerDecade - slope_m0_mean_mPerDecade), 0.5) AS med_abs_diff_m2_mean
    FROM depthTrends
""").show(vertical=True)


rows = [r.asDict() for r in depthTrends.orderBy("species_id", "hemisphere").collect()]
with open("data/outputs/e1_depth_trends.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)


spark.stop()