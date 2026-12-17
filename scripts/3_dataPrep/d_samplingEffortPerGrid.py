from pyspark.sql import SparkSession, functions as F

spark = (
    SparkSession.builder
    .master("local[4]")
    .config("spark.driver.memory", "12g")
    .getOrCreate()
)


obisFish = spark.read.option("pathGlobFilter", "*.parquet").parquet("data/clean/obis_fish")

obisFish.createOrReplaceTempView("obisFish")



# Tai moi o luoi 0.25o, mỗi năm, đếm xem có bao nhiêu sự kiện khảo sát (event_key) đã ghi nhận bất kỳ loài cá nào (trong 13465 loài). 
# Ô lưới có effort_events = 1000 -> Khảo sát dày
# effort_events = 10 -> khảo sát thưa
effortGridYear = spark.sql("""
    WITH per_event AS (
        SELECT 
            grid_lat, grid_lon, year, event_key,
            COUNT(*) AS n_rows,
            COUNT(*) FILTER (WHERE depth_clean_ok = true) AS n_rows_depth
        FROM obisFish
        GROUP BY grid_lat, grid_lon, year, event_key
        )
    
    SELECT 
        grid_lat, grid_lon, year,
        COUNT(*) AS effort_events,
        SUM(n_rows) AS effort_rows,
        COUNT(*) FILTER (WHERE n_rows_depth > 0) AS effort_events_depth,
        SUM(n_rows_depth) AS effort_rows_depth
    FROM per_event
    GROUP BY grid_lat, grid_lon, year
""")

effortGridYear.coalesce(4).write.mode("overwrite").parquet("data/clean/effort_grid_year.parquet")




effort = spark.read.parquet("data/clean/effort_grid_year.parquet")

effort.count()
effort.show(5)

effort.createOrReplaceTempView("effort")
spark.sql("""
    SELECT
        COUNT(*) AS totalCellAllYears,
        MIN(effort_events) AS minEv,
        MAX(effort_events) AS maxEv,
        percentile_approx(effort_events, array(0.5, 0.9, 0.95, 0.99)) AS pctsEv
    FROM effort
""").show(truncate = False)