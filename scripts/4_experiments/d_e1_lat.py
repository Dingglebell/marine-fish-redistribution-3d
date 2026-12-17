from pyspark.sql import SparkSession, functions as F
import csv

spark = (
    SparkSession.builder
    .master("local[4]")
    .config("spark.driver.memory", "12g")
    .getOrCreate()
)


annualLat = spark.read.option("pathGlobFilter", "*.parquet").parquet("data/outputs/nd3_annual_lat.parquet")

annualLat.createOrReplaceTempView("annualLat")


latTrends = spark.sql("""
    SELECT 
        species_id, 
        hemisphere, 
        COUNT(*) AS n_year,

        --Xem toc do dich chuyen cua moi loai qua tung nam, bang chi so vi do tinh tren 3 pp hieu chinh
        --111.1 * 10: regr_slope trả về độ vĩ độ / 1 năm; nhân 111.1 đổi ra km / 1 năm
        --chu vi Trái Đất theo kinh tuyến ~40.008 km ÷ 360° ≈ 111,1 km/độ; khác với kinh độ, khoảng cách 1° vĩ độ gần như đều nhau ở mọi nơi trên Trái Đất -> ra km/năm
        regr_slope(lat_m0, year) * 111.1 * 10 AS slope_m0_kmPerDecade, --ham tong hop co san trong Spark SQL
        regr_slope(lat_m1, year) * 111.1 * 10 AS slope_m1_kmPerDecade, 
        regr_slope(lat_m2, year) * 111.1 * 10 AS slope_m2_kmPerDecade,
        regr_slope(lat_m2_cap05, year) * 111.1 * 10 AS slope_m2capAt05_kmPerDecade
  
    FROM annualLat
    GROUP BY species_id, hemisphere
    HAVING COUNT(*) >= 15
        AND COUNT(*) FILTER (WHERE year BETWEEN 1993 AND 2008) >= 5
        AND COUNT(*) FILTER (WHERE year BETWEEN 2009 AND 2024) >= 5
""")


latTrends.createOrReplaceTempView("latTrends")

spark.sql("""
    SELECT
        --Do doc cua toc do trung vi toan cau
        percentile_approx(slope_m0_kmPerDecade, 0.5) AS m0,
        percentile_approx(slope_m1_kmPerDecade, 0.5) AS m1,
        percentile_approx(slope_m2_kmPerDecade, 0.5) AS m2,
        percentile_approx(slope_m2capAt05_kmPerDecade, 0.5) AS m2capAt05,

        -- Ty le loai dich chuyen ve phia cuc
        ROUND(COUNT(*) FILTER (WHERE slope_m0_kmPerDecade > 0) * 100 / COUNT(*), 2) AS pct_poleward_m0,
        ROUND(COUNT(*) FILTER (WHERE slope_m1_kmPerDecade > 0) * 100 / COUNT(*), 2) AS pct_poleward_m1,
        ROUND(COUNT(*) FILTER (WHERE slope_m2_kmPerDecade > 0) * 100 / COUNT(*), 2) AS pct_poleward_m2,
        ROUND(COUNT(*) FILTER (WHERE slope_m2capAt05_kmPerDecade > 0) * 100 / COUNT(*), 2) AS pct_poleward_m2capAt05,

        --Ty le dao chieu sau khi hieu chinh (trai dau voi m0)
        COUNT(*) FILTER (WHERE slope_m0_kmPerDecade * slope_m1_kmPerDecade < 0) * 100 / COUNT(*) AS pct_reverseAfterBiasCorrection_m1,
        COUNT(*) FILTER (WHERE slope_m0_kmPerDecade * slope_m2_kmPerDecade < 0) * 100 / COUNT(*) AS pct_reverseAfterBiasCorrection_m2,
        COUNT(*) FILTER (WHERE slope_m0_kmPerDecade * slope_m2capAt05_kmPerDecade < 0) * 100 / COUNT(*) AS pct_reverseAfterBiasCorrection_m2capAt05,

        --Muc chenh lech trung vi
        percentile_approx(ABS(slope_m1_kmPerDecade - slope_m0_kmPerDecade), 0.5) AS med_abs_diff_m1,
        percentile_approx(ABS(slope_m2_kmPerDecade - slope_m0_kmPerDecade), 0.5) AS med_abs_diff_m2,
        percentile_approx(ABS(slope_m2capAt05_kmPerDecade - slope_m0_kmPerDecade), 0.5) AS med_abs_diff_m2capAt05

        FROM latTrends
""").show(vertical = True)


rows = [r.asDict() for r in latTrends.orderBy("species_id", "hemisphere").collect()]
with open("data/outputs/e1_lat_trends.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)

spark.stop()