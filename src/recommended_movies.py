from pyspark.sql import SparkSession
from pyspark.sql.functions import col, explode
from pyspark.ml.recommendation import ALS

from utils import download_movielens

spark = (
    SparkSession.builder
    .appName("MovieLens Recommendations")
    .master("local[*]")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

print("Loading data...")
data_path = download_movielens("data")

ratings_path = f"{data_path}/u.data"
movies_path = f"{data_path}/u.item"

ratings = (
    spark.read.csv(ratings_path, sep="\t", inferSchema=True)
    .toDF("user_id", "movie_id", "rating", "timestamp")
    .select(
        col("user_id").cast("int"),
        col("movie_id").cast("int"),
        col("rating").cast("float")
    )
)

movies = (
    spark.read.csv(movies_path, sep="|", inferSchema=True)
    .toDF("movie_id", "title", "release_date", "video_release", "imdb_url", *[f"g{i}" for i in range(19)])
    .select(col("movie_id").cast("int"), col("title"))
)

train_data, test_data = ratings.randomSplit([0.8, 0.2], seed=42)

print("Training best ALS model (rank=40, regParam=0.1)...")

als = ALS(
    userCol="user_id",
    itemCol="movie_id",
    ratingCol="rating",
    rank=40,
    regParam=0.1,
    maxIter=15,
    coldStartStrategy="drop"
)

model = als.fit(train_data)

example_user = 148

user_df = spark.createDataFrame([(example_user,)], ["user_id"])

recs = model.recommendForUserSubset(user_df, 10)

recs_exploded = (
    recs
    .select(col("user_id"), explode(col("recommendations")).alias("rec"))
    .select(
        col("user_id"),
        col("rec.movie_id").alias("movie_id"),
        col("rec.rating").alias("predicted_rating")
    )
)

final_recs = (
    recs_exploded
    .join(movies, on="movie_id", how="left")
    .orderBy(col("predicted_rating").desc())
)

print(f"\nTop 10 recommendations for user {example_user}:")
final_recs.show(truncate=False)

spark.stop()
