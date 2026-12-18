from pyspark.sql import SparkSession, functions as F

spark = (
    SparkSession.builder
    .master("local[4]")
    .config("spark.driver.memory", "8g")
    .config("spark.sql.session.timeZone", "UTC")
    .config("spark.sql.shuffle.partitions", "64")
    .getOrCreate()
)
obis = spark.read.option("pathGlobFilter", "*.parquet").parquet("data/clean/obis")


#Cach 1
# fishClasses =  ["Teleostei", "Elasmobranchii", "Chondrostei", "Holocephali", "Myxini", "Petromyzonti", "Coelacanthi"]



#DOC project.json lay fishClasses[] luon
import json
with open("configuration/project.json") as f:
    cfg = json.load(f)
fishClasses = cfg["fish_classes"] 



#loc data lay 7 lop ca thoi
df = obis.filter(F.col("class").isin(fishClasses))

df = df.where("""
    absence IS NOT TRUE 
    AND marine = TRUE 
    AND species_id IS NOT NULL
    AND lat BETWEEN -90 AND 90 AND lon BETWEEN -180 AND 180
    AND NOT COALESCE(array_contains(flags, 'ON_LAND'), false)
    AND (coordinate_uncertainty_m IS NULL OR coordinate_uncertainty_m <= 25000)
""")


#them 4 cot moi
df = (
    df.withColumn("grid_lat", F.expr("ROUND(lat * 4) / 4"))
    .withColumn("grid_lon", F.expr("ROUND(lon * 4) / 4"))
    .withColumn("event_key", F.expr("concat_ws('|', dataset_id, CAST(ROUND(lat, 4) AS STRING), CAST(ROUND(lon, 4) AS STRING), CAST(date_start AS STRING))"))
    .withColumn("depth_clean_ok", (F.expr("""
        depth_valid = true
        AND NOT COALESCE(array_contains(flags, 'DEPTH_EXCEEDS_BATH'), false)
        AND (min_depth_m IS NULL OR max_depth_m IS NULL OR (max_depth_m - min_depth_m) <= 100)""")))
)


#xem thu
df.select("species", "lat", "grid_lat", "lon", "grid_lon", "event_key", "depth_m", "depth_clean_ok").show(5, truncate=False)


dfToWrite = (
    df.select(
        #Truy vet
        "record_id", "dataset_id", "occurrence_id", "event_id", "event_key",

        #Phan loai
        "species_id", "species", "scientific_name", "class", "order", "family", "genus", "brackish", "redlist_category",

        #Khong gian
        "lat", "lon", "grid_lat", "grid_lon", "coordinate_uncertainty_m", "bathymetry_m", "shoredistance_m",

        #Thoi gian
        "year", "month", "month_valid", "date_start", "date_end",

        #Do sau
        "depth_m", "min_depth_m", "max_depth_m", "depth_valid", "depth_clean_ok",

        #Lay mau
        "basis_of_record", "individual_count"
    )
    .repartition(F.col("year"), F.expr("pmod(hash(record_id), 2)"))
)



#Ghi bảng sau khi filter cac truong can thiet, cac dong can thiet
dfToWrite.write.mode("overwrite").partitionBy("year").parquet("data/clean/obis_fish")


spark.stop()