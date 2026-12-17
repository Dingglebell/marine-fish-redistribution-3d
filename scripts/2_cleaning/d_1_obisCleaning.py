from pyspark.sql import SparkSession, functions as F
import time


t0 = time.perf_counter()


#Tao spark session
spark = (
    SparkSession.builder
    .master("local[8]") #song song 8 luong CPU
    .config("spark.driver.memory", "12g") #12gb ram 
    .config("spark.sql.session.timeZone", "UTC") #khoa mui gio o UTC
    .config("spark.sql.shuffle.partitions", "64") #phan vung shuffle cho 8 luong CPU
    .getOrCreate()
)



#Doc data raw
obisRaw = spark.read.option("pathGlobFilter", "*.parquet").parquet("data/raw/obis")



#Loc cac truong du lieu can thiet
obisRaw.createOrReplaceTempView("obisRawTable")
obisClean1 = spark.sql("""
      SELECT 
            --1. Truy vet data
            _id AS record_id, 
            dataset_id,
            COALESCE(_occurrence_id, interpreted.occurrenceID) AS occurrence_id,
            COALESCE(_event_id, interpreted.eventID) AS event_id,
            interpreted.parentEventID AS parent_event_id,
            interpreted.collectionCode AS collection_code,
            interpreted.institutionCode AS institution_code,
    
            --2. Phan loai sinh vat
            interpreted.speciesid AS species_id,
            interpreted.species AS species,
            interpreted.aphiaid AS aphia_id,
            interpreted.scientificName AS scientific_name,
            interpreted.taxonRank AS taxon_rank,
            interpreted.kingdom AS kingdom,
            interpreted.phylum AS phylum,
            interpreted.class AS class,
            interpreted.order AS order,
            interpreted.family AS family,
            interpreted.genus AS genus,
            interpreted.marine AS marine,
            interpreted.brackish AS brackish,
            interpreted.redlist_category AS redlist_category,
    
            --3. Khong gian, dia hinh
            interpreted.decimalLatitude AS lat,
            interpreted.decimalLongitude AS lon,
            interpreted.coordinateUncertaintyInMeters AS coordinate_uncertainty_m,
            interpreted.bathymetry AS bathymetry_m,
            interpreted.shoredistance AS shoredistance_m,
            interpreted.waterBody AS water_body,
    
            --4. Thoi gian
            interpreted.date_year AS year, 
            CASE 
                WHEN                 
                    YEAR(timestamp_millis(interpreted.date_start)) = YEAR(timestamp_millis(interpreted.date_end)) 
                    AND MONTH(timestamp_millis(interpreted.date_start)) = MONTH(timestamp_millis(interpreted.date_end))
                THEN 
                    MONTH(timestamp_millis(interpreted.date_start))
                ELSE
                    NULL
            END AS month,
            interpreted.date_start AS date_start,
            interpreted.date_end AS date_end,
            interpreted.eventDate AS event_date_raw,
    
            --5. Do sau
            interpreted.depth AS depth_m,
            interpreted.minimumDepthInMeters AS min_depth_m,
            interpreted.maximumDepthInMeters AS max_depth_m,
    
            --6. Chat luong lay mau
            dropped,
            absence, 
            flags,
            interpreted.basisOfRecord AS basis_of_record,
            interpreted.samplingProtocol AS sampling_protocol,
            interpreted.samplingEffort AS sampling_effort,
            interpreted.individualCount AS individual_count,
            interpreted.organismQuantity AS organism_quantity,
            interpreted.organismQuantityType AS organism_quantity_type
            
        FROM obisRawTable
""")

# Lay them 2 cot chat luong nua 
obisClean2 = (
    obisClean1
    .withColumn("month_valid", F.col("month").isNotNull())
    .withColumn("depth_valid", (F.col("depth_m").isNotNull()) & (F.col("depth_m") >= 0))
)


#ghi parquet vao /clean/
obisToWrite = (
    obisClean2
    .where("dropped IS NOT TRUE AND year BETWEEN 1993 AND 2024")
    .repartition(F.col("year"), F.expr("pmod(hash(record_id), 4)"))
)
obisToWrite.write.mode("overwrite").partitionBy("year").parquet(
    "data/clean/obis"
)


#df dung xem chat luong cac truong du lieu khac ra sao 
obisQualityCheck = (
    obisClean2
    .withColumn("ok_present", F.expr("dropped IS NOT TRUE AND absence IS NOT TRUE"))
    .withColumn("ok_timescope", F.expr("ok_present AND year BETWEEN 1993 AND 2024"))
    .withColumn("ok_species", F.expr("ok_timescope AND marine = true AND species_id IS NOT NULL"))
    .withColumn("ok_coord", F.expr("ok_species AND lat BETWEEN -90 AND 90 AND lon BETWEEN -180 AND 180"))
    .withColumn("ok_depth", (F.expr("ok_coord")) & (F.col("depth_m") >= 0) & (F.col("depth_m").isNotNull()))
    .withColumn("ok_month", F.expr("ok_coord") & F.col("month").isNotNull())
)





print(f"Hoàn tất trong {time.perf_counter() - t0:.1f} giây")

spark.stop()