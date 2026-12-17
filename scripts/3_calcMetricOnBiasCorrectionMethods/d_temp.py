from pyspark.sql import SparkSession, functions as F

spark = (
    SparkSession.builder
    .master("local[4]")
    .config("spark.driver.memory", "12g")
    .getOrCreate()
)

obisFish = spark.read.parquet("data/clean/obis_fish")
obisFish.createOrReplaceTempView("obisFish")

eligibleSp = spark.read.parquet("data/clean/eligible_species.parquet")
eligibleSp.createOrReplaceTempView("eligibleSp")

grid = spark.read.parquet("data/clean/grid_regions.parquet")
grid.createOrReplaceTempView("grid")

effort = spark.read.parquet("data/clean/effort_grid_year.parquet")
effort.createOrReplaceTempView("effort")

grep3d = spark.read.parquet("data/clean/grep_obis_3d")
grep3d.createOrReplaceTempView("grep3d")



# 1. Lay 54 tang sau that tu grep3d va chia thanh 54 khoang [d_low, d_high) theo trung diem
levels = sorted([r[0] for r in grep3d.select("depth_level_m").distinct().collect()])
print("So tang sau GREP:", len(levels), "| min:", levels[0], "| max:", levels[-1])

bins = []
for i, d in enumerate(levels):
    low = 0.0 if i == 0 else (levels[i - 1] + d) / 2.0
    high = 2000.0001 if i == len(levels) - 1 else (d + levels[i + 1]) / 2.0
    bins.append((low, high, d))

depthBins = spark.createDataFrame(bins, ["d_low", "d_high", "depth_level_m"])
depthBins.createOrReplaceTempView("depthBins")



# 2. Ghep OBIS 3D (2.045 loai dat chuan) voi 54 tang sau va nhiet do GREP
linkedTemp = spark.sql("""
    WITH fish_3d AS (
        SELECT
            species_id,
            dataset_id,
            hemisphere,
            year,
            month,
            grid_lat,
            CASE WHEN grid_lon = 180.0 THEN -180.0 ELSE grid_lon END AS grep_lon,
            depth_m,
            effort_events_depth
        FROM obisFish
        JOIN eligibleSp USING (species_id)
        JOIN grid USING (grid_lat, grid_lon)
        JOIN effort USING (grid_lat, grid_lon, year)
        WHERE eligible_3d = true
          AND month_valid = true
          AND depth_clean_ok = true
          AND effort_events_depth > 0
    ),
    fish_binned AS (
        SELECT
            f.*,
            b.depth_level_m
        FROM fish_3d f
        LEFT JOIN depthBins b
          ON f.depth_m >= b.d_low AND f.depth_m < b.d_high
    )
    SELECT
        f.species_id,
        f.dataset_id,
        f.hemisphere,
        f.year,
        f.month,
        f.grid_lat,
        f.grep_lon,
        f.depth_m,
        f.depth_level_m,
        f.effort_events_depth,
        gr.thetao_mean,
        gr.thetao_std
    FROM fish_binned f
    LEFT JOIN grep3d gr
      ON f.grid_lat = gr.grid_lat
     AND f.grep_lon = gr.grid_lon
     AND f.year = gr.year
     AND f.month = gr.month
     AND f.depth_level_m = gr.depth_level_m
""")


# 3. Ghi bang ghep gon
linkedTemp.repartition(16).write.mode("overwrite").parquet("data/clean/obis_fish_temp.parquet")



# 4. Kiem ke ty le ghep thanh cong & ly do khong ghep duoc
fishTemp = spark.read.parquet("data/clean/obis_fish_temp.parquet")
fishTemp.createOrReplaceTempView("fishTemp")

#thetao: theta ocean (sea water potential temperature), temp nay la temp da tru 1 luong nhiet nho sinh ra do ap suat day bien -> so sanh cong bang nhiet do giua cac tang sau khac nhau 
spark.sql("""
    SELECT
        COUNT(*) AS total_3d_rows,
        COUNT(*) FILTER (WHERE thetao_mean IS NOT NULL) AS matched_rows,
        COUNT(*) FILTER (WHERE depth_m > 2000) AS unmatched_gt_2000m,
        COUNT(*) FILTER (WHERE depth_m <= 2000 AND thetao_mean IS NULL) AS unmatched_land_or_seafloor,
        ROUND(COUNT(*) FILTER (WHERE thetao_mean IS NOT NULL) * 100.0 / COUNT(*), 2) AS match_pct
    FROM fishTemp
""").show(truncate=False)

# 1. Tach ro ly do khong ghep duoc: o dat lien GREP vs sau hon day mo hinh GREP
spark.sql("""
    WITH grep_cells AS (
        SELECT grid_lat, grid_lon, MAX(depth_level_m) AS max_grep_depth
        FROM grep3d
        GROUP BY grid_lat, grid_lon
    )
    SELECT
        COUNT(*) FILTER (WHERE f.thetao_mean IS NOT NULL) AS matched_rows,
        COUNT(*) FILTER (WHERE f.depth_m > 2000) AS gt_2000m,
        COUNT(*) FILTER (WHERE f.depth_m <= 2000 AND f.thetao_mean IS NULL AND c.grid_lat IS NULL) AS grep_land_cell,
        COUNT(*) FILTER (WHERE f.depth_m <= 2000 AND f.thetao_mean IS NULL AND c.grid_lat IS NOT NULL AND f.depth_level_m > c.max_grep_depth) AS below_model_seafloor,
        COUNT(*) FILTER (WHERE f.depth_m <= 2000 AND f.thetao_mean IS NULL AND c.grid_lat IS NOT NULL AND f.depth_level_m <= c.max_grep_depth) AS other_missing_level
    FROM fishTemp f
    LEFT JOIN grep_cells c
      ON f.grid_lat = c.grid_lat AND f.grep_lon = c.grid_lon
""").show(truncate=False)

# 2. Tinh M0, M1, M2 cho chieu O nhiet (giong het khung Vi do)
annualTemp = spark.sql("""
    WITH matched AS (
        SELECT
            species_id, hemisphere, year, grid_lat, grep_lon,
            thetao_mean, thetao_std,
            1.0 / effort_events_depth AS raw_weight_depth
        FROM fishTemp
        WHERE thetao_mean IS NOT NULL
    ),
    m0_m2 AS (
        SELECT
            species_id, hemisphere, year,
            COUNT(*) AS n_row,
            AVG(thetao_mean) AS temp_m0,
            SUM(raw_weight_depth * thetao_mean) / SUM(raw_weight_depth) AS temp_m2,
            SUM(LEAST(raw_weight_depth, 0.5) * thetao_mean) / SUM(LEAST(raw_weight_depth, 0.5)) AS temp_m2_cap05,
            AVG(thetao_std) AS thetao_std_mean
        FROM matched
        GROUP BY species_id, hemisphere, year
    ),
    cell_level AS (
        SELECT
            species_id, hemisphere, year, grid_lat, grep_lon,
            AVG(thetao_mean) AS cell_temp
        FROM matched
        GROUP BY species_id, hemisphere, year, grid_lat, grep_lon
    ),
    m1 AS (
        SELECT
            species_id, hemisphere, year,
            COUNT(*) AS n_cell,
            AVG(cell_temp) AS temp_m1
        FROM cell_level
        GROUP BY species_id, hemisphere, year
    )
    SELECT *
    FROM m0_m2
    JOIN m1 USING (species_id, hemisphere, year)
""")

annualTemp.coalesce(1).write.mode("overwrite").parquet("data/outputs/nd3_annual_temp.parquet")

savedTemp = spark.read.parquet("data/outputs/nd3_annual_temp.parquet")
print("So dong species-hemisphere-year (Temp):", savedTemp.count())
savedTemp.orderBy("species_id", "hemisphere", "year").show(10)


# Để biết "việc loài cá dịch chuyển có giúp nó né bớt nóng lên hay không" (RQ3), ta cố định tập các điểm 3D (grid_lat, grid_lon, depth_level_m) nơi loài đó từng xuất hiện trong 5 năm đầu tiên (first_year → first_year + 4).
# Sau đó ta tra nhiệt độ trung bình năm của GREP qua đủ cả 32 năm 1993–2024 tại đúng các điểm 3D đứng yên đó → đó chính là mức ấm lên mà loài cá sẽ phải chịu nếu đứng yên không di chuyển!

fixedBaseline = spark.sql("""
    WITH grep_annual AS (
        SELECT
            grid_lat, grid_lon, depth_level_m, year,
            AVG(thetao_mean) AS annual_thetao
        FROM grep3d
        GROUP BY grid_lat, grid_lon, depth_level_m, year
    ),
    sp_first_year AS (
        SELECT
            species_id, hemisphere,
            MIN(year) AS first_year
        FROM fishTemp
        WHERE thetao_mean IS NOT NULL
        GROUP BY species_id, hemisphere
    ),
    baseline_voxels AS (
        SELECT DISTINCT
            f.species_id, f.hemisphere,
            f.grid_lat, f.grep_lon AS grid_lon, f.depth_level_m
        FROM fishTemp f
        JOIN sp_first_year fy
          ON f.species_id = fy.species_id AND f.hemisphere = fy.hemisphere
        WHERE f.thetao_mean IS NOT NULL
          AND f.year BETWEEN fy.first_year AND fy.first_year + 4
    )
    SELECT
        b.species_id, b.hemisphere, g.year,
        COUNT(*) AS n_baseline_voxels,
        AVG(g.annual_thetao) AS fixed_baseline_temp
    FROM baseline_voxels b
    JOIN grep_annual g
      ON b.grid_lat = g.grid_lat
     AND b.grid_lon = g.grid_lon
     AND b.depth_level_m = g.depth_level_m
    GROUP BY b.species_id, b.hemisphere, g.year
""")

fixedBaseline.coalesce(1).write.mode("overwrite").parquet("data/outputs/nd3_annual_fixed_baseline_temp.parquet")

savedBase = spark.read.parquet("data/outputs/nd3_annual_fixed_baseline_temp.parquet")
print("So dong fixed baseline temp:", savedBase.count())
savedBase.orderBy("species_id", "hemisphere", "year").show(10)

spark.stop()