from pyspark.sql import SparkSession, functions as F

spark = (
    SparkSession.builder
    .getOrCreate()
)

fish = spark.read.option("pathGlobFilter", "*.parquet").parquet("data/clean/obis_fish")
hauls = spark.read.option("pathGlobFilter", "*.parquet").parquet("data/clean/fishglob/hauls.parquet")

fish.createOrReplaceTempView("obis_fish")
hauls.createOrReplaceTempView("fg_hauls")

#Tao gridRegions
gridRegions = spark.sql("""
    WITH all_cells AS (
        SELECT grid_lat, grid_lon FROM obis_fish
        UNION
        SELECT grid_lat, grid_lon FROM fg_hauls
        WHERE grid_lat IS NOT NULL AND grid_lon IS NOT NULL
    )
    SELECT
        grid_lat,
        grid_lon,
        CASE 
            WHEN grid_lat >= 0 
            THEN 'NH' 
            ELSE 'SH' 
        END AS hemisphere,
        CASE 
            WHEN ABS(grid_lat) < 23.5 THEN 'Tropical' 
            WHEN ABS(grid_lat) < 60 THEN 'Temperate'
            ELSE 'Polar'
        END AS lat_zone
    FROM all_cells
""")


#ghep 2 cột trên thành 6 dải vùng vĩ mô (NH_Temperate, SH_Tropical...)
gridRegions = (
    gridRegions.withColumn("region_band", F.expr("concat_ws('_', hemisphere, lat_zone)"))
)


#Ghi ra disk
gridRegions.coalesce(1).write.mode("overwrite").parquet("data/clean/grid_regions.parquet")

spark.stop()