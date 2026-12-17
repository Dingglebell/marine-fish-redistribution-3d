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



linked = spark.sql("""
    SELECT 
        species_id,
        hemisphere,
        year,
        lat,
        grid_lat,
        grid_lon,
        effort_events,
        1.0 / effort_events AS raw_weight
    FROM obisFish
    JOIN eligibleSp USING (species_id)
    JOIN grid USING (grid_lat, grid_lon)
    JOIN effort USING (grid_lat, grid_lon, year)
    WHERE eligible_lat = true
""")


linked.createOrReplaceTempView("linked")
linked.show(5)

annualLat = spark.sql("""
    WITH m0_m2 AS
    (
        SELECT
            species_id, 
            hemisphere, 
            year,
            COUNT(*) as n_row,
            AVG(ABS(lat)) AS lat_m0, --Trung binh tho
            SUM(raw_weight * ABS(lat)) / SUM(raw_weight) AS lat_m2, --Trong so no luc chuan

            --m2 chan tran p90 = 0.5 de kiem tra do nhay E3
            SUM(LEAST(raw_weight, 0.5) * ABS(lat)) / SUM(LEAST(raw_weight, 0.5)) AS lat_m2_cap05   
        FROM linked
        GROUP BY species_id, hemisphere, year
    ),
    cell_level AS
    (
        SELECT 
            species_id, 
            hemisphere, 
            year, 
            grid_lat, 
            grid_lon, 
            AVG(ABS(lat)) AS cell_lat --ep moi o grid x year con 1 dong 
        FROM linked
        GROUP BY species_id, hemisphere, year, grid_lat, grid_lon
    ),
    m1 AS
    (
        SELECT 
            species_id, 
            hemisphere, 
            year, 
            COUNT(*) AS n_cell,
            AVG(cell_lat) AS lat_m1 --can bang theo o grid
        FROM cell_level
        GROUP BY species_id, hemisphere, year
    )

    SELECT *
    FROM m0_m2
    JOIN m1 USING (species_id, hemisphere, year)
""")


#ghi ra disk
annualLat.coalesce(1).write.mode("overwrite").parquet("data/outputs/nd3_annual_lat.parquet")

savedLat = spark.read.parquet("data/outputs/nd3_annual_lat.parquet")
print("So dong species-hemisphere-year:", savedLat.count())
savedLat.orderBy("species_id", "hemisphere", "year").show(10)



spark.stop()