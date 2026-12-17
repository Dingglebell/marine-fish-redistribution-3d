from pyspark.sql import SparkSession, functions as F

spark = (
    SparkSession.builder
    .master("local[4]")
    .getOrCreate()
)



fish = spark.read.option("pathGlobFilter", "*.parquet").parquet("data/clean/obis_fish")
fish.createOrReplaceTempView("obis_fish")

# 1. Dem so dong, so su kien, so nam cho tung loai ca
spStats = spark.sql("""
    SELECT
        species_id,
        FIRST(species) AS species,
        FIRST(class) AS class,
        FIRST(order) AS order,
        FIRST(family) AS family,

        -- Chieu vi do (toan bo obis_fish)
        COUNT(*) AS n_rows_lat,
        COUNT(DISTINCT event_key) AS n_events_lat,
        COUNT(DISTINCT year) AS n_years_lat,
        COUNT(DISTINCT year) FILTER (WHERE year <= 2008) AS n_years_lat_early,
        COUNT(DISTINCT year) FILTER (WHERE year >= 2009) AS n_years_lat_late,
        COUNT(DISTINCT dataset_id) AS n_datasets_lat,

        -- Chieu do sau (depth_clean_ok = true)
        COUNT(*) FILTER (WHERE depth_clean_ok = true) AS n_rows_depth,
        COUNT(DISTINCT event_key) FILTER (WHERE depth_clean_ok = true) AS n_events_depth,
        COUNT(DISTINCT year) FILTER (WHERE depth_clean_ok = true) AS n_years_depth,
        COUNT(DISTINCT year) FILTER (WHERE depth_clean_ok = true AND year <= 2008) AS n_years_depth_early,
        COUNT(DISTINCT year) FILTER (WHERE depth_clean_ok = true AND year >= 2009) AS n_years_depth_late,

        -- Du 3 chieu (month_valid = true AND depth_clean_ok = true, cho GREP)
        COUNT(*) FILTER (WHERE month_valid = true AND depth_clean_ok = true) AS n_rows_3d,
        COUNT(DISTINCT event_key) FILTER (WHERE month_valid = true AND depth_clean_ok = true) AS n_events_3d,
        COUNT(DISTINCT year) FILTER (WHERE month_valid = true AND depth_clean_ok = true) AS n_years_3d,
        COUNT(DISTINCT year) FILTER (WHERE month_valid = true AND depth_clean_ok = true AND year <= 2008) AS n_years_3d_early,
        COUNT(DISTINCT year) FILTER (WHERE month_valid = true AND depth_clean_ok = true AND year >= 2009) AS n_years_3d_late
    FROM obis_fish
    GROUP BY species_id
""")

# 2. Gan 3 co dat chuan theo nguong da khoa trong project.json (100 dong, 20 su kien, 15 nam, >=5 nam moi nua)
spElig = (
    spStats
    .withColumn("eligible_lat", F.expr("""
        n_rows_lat >= 100 AND n_events_lat >= 20
        AND n_years_lat >= 15 AND n_years_lat_early >= 5 AND n_years_lat_late >= 5
    """))
    .withColumn("eligible_depth", F.expr("""
        n_rows_depth >= 100 AND n_events_depth >= 20
        AND n_years_depth >= 15 AND n_years_depth_early >= 5 AND n_years_depth_late >= 5
    """))
    .withColumn("eligible_3d", F.expr("""
        n_rows_3d >= 100 AND n_events_3d >= 20
        AND n_years_3d >= 15 AND n_years_3d_early >= 5 AND n_years_3d_late >= 5
    """))
)

# 3. Luu bang danh sach loai dat chuan (chi giu cac loai dat it nhat 1 chieu)
spEligToWrite = spElig.where("eligible_lat = true OR eligible_depth = true OR eligible_3d = true")
spEligToWrite.coalesce(1).write.mode("overwrite").parquet("data/clean/eligible_species.parquet")

# 4. In tong so loai dat chuan o tung chieu
spElig.createOrReplaceTempView("sp_elig")
spark.sql("""
    SELECT
        COUNT(*) AS total_species,
        COUNT(*) FILTER (WHERE eligible_lat = true) AS n_eligible_lat,
        COUNT(*) FILTER (WHERE eligible_depth = true) AS n_eligible_depth,
        COUNT(*) FILTER (WHERE eligible_3d = true) AS n_eligible_3d
    FROM sp_elig
""").show()