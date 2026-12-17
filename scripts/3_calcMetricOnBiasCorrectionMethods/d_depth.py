from pyspark.sql import SparkSession, functions as F

spark = (
    SparkSession.builder
    .master("local[4]")
    .config("spark.driver.memory", "12g")
    .getOrCreate()
)

obisFish = spark.read.option("pathGlobFilter", "*.parquet").parquet("data/clean/obis_fish")
obisFish.createOrReplaceTempView("obisFish")

eligibleSp = spark.read.option("pathGlobFilter", "*.parquet").parquet("data/clean/eligible_species.parquet")
eligibleSp.createOrReplaceTempView("eligibleSp")

grid = spark.read.option("pathGlobFilter", "*.parquet").parquet("data/clean/grid_regions.parquet")
grid.createOrReplaceTempView("grid")

effort = spark.read.option("pathGlobFilter", "*.parquet").parquet("data/clean/effort_grid_year.parquet")
effort.createOrReplaceTempView("effort")


linkedDepth = spark.sql("""
    SELECT 
        species_id,
        hemisphere,
        year,
        depth_m,
        grid_lat,
        grid_lon,
        effort_events_depth,
        1.0 / effort_events_depth AS raw_weight_depth
    FROM obisFish
    JOIN eligibleSp USING (species_id)
    JOIN grid USING (grid_lat, grid_lon)
    JOIN effort USING (grid_lat, grid_lon, year)
    WHERE eligible_depth = true
        AND depth_clean_ok = true
        AND effort_events_depth > 0
""")

linkedDepth.createOrReplaceTempView("linkedDepth")


annualDepth = spark.sql("""
    WITH m0_m2 AS
    (
        SELECT 
            species_id, 
            hemisphere, 
            year,
            COUNT(*) AS n_row,
            percentile_approx(depth_m, 0.5) AS depth_m0_med, --Trung vi m0
            AVG(depth_m) AS depth_m0_mean,  --Trung binh m0
            SUM(raw_weight_depth * depth_m) / SUM(raw_weight_depth) AS depth_m2_mean, --Trung binh m2
            SUM(LEAST(raw_weight_depth, 0.5) * depth_m) / SUM(LEAST(raw_weight_depth, 0.5)) AS depth_m2_capAtPct05

        FROM linkedDepth
        GROUP BY species_id, hemisphere, year
    ),
    cell_level AS --Gom cac ban ghi cua cung 1 loai trong 1 o luoi = 1 dong dai dien
    (
        SELECT 
            species_id,
            hemisphere,
            year,
            grid_lat,
            grid_lon,
            percentile_approx(depth_m, 0.5) AS cell_depth_med,
            AVG(depth_m) AS cell_depth_mean
        FROM linkedDepth
        GROUP BY species_id, hemisphere, year, grid_lat, grid_lon
    ),
    m1 AS
    (
        SELECT 
            species_id,
            hemisphere,
            year,
            COUNT(*) AS n_cell,
            percentile_approx(cell_depth_med, 0.5) AS depth_m1_med,
            AVG(cell_depth_mean) AS depth_m1_mean

        FROM cell_level
        GROUP BY species_id, hemisphere, year
    ),
    w_ordered AS (
        SELECT
            species_id, hemisphere, year, depth_m,
            SUM(raw_weight_depth) OVER (
                PARTITION BY species_id, hemisphere, year
                ORDER BY depth_m
                ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
            ) AS cum_w,
            SUM(raw_weight_depth) OVER (PARTITION BY species_id, hemisphere, year) AS total_w
        FROM linkedDepth
    ),
    m2_med AS (
        SELECT
            species_id, hemisphere, year,
            MIN(depth_m) AS depth_m2_med
        FROM w_ordered
        WHERE cum_w >= 0.5 * total_w
        GROUP BY species_id, hemisphere, year
    )

    SELECT *
    FROM m0_m2
    JOIN m1 USING (species_id, hemisphere, year)
    JOIN m2_med USING (species_id, hemisphere, year)
""")

#ghi ra disk
annualDepth.coalesce(1).write.mode("overwrite").parquet("data/outputs/nd3_annual_depth.parquet")


df = spark.read.parquet("data/outputs/nd3_annual_depth.parquet")

df.count()
df.show(10)
spark.stop()