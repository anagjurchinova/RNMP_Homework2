from pyspark.sql import SparkSession
from pyspark.sql.functions import col
from pyspark.ml.recommendation import ALS
from pyspark.ml.evaluation import RegressionEvaluator

from utils import download_movielens

spark = (
    SparkSession.builder
    .appName("MovieLens Recommender")
    .master("local[*]")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

data_path = download_movielens("data")
ratings_file = f"{data_path}/u.data"

ratings = (
    spark.read.csv(ratings_file, sep="\t", inferSchema=True)
    .toDF("user_id", "movie_id", "rating", "timestamp")
    .select(
        col("user_id").cast("int"),
        col("movie_id").cast("int"),
        col("rating").cast("float")
    )
)

print("Number of ratings:", ratings.count())

train_data, test_data = ratings.randomSplit([0.8, 0.2], seed=42)

print("Training ALS model...")

als = ALS(
    userCol="user_id",
    itemCol="movie_id",
    ratingCol="rating",
    rank=20,
    maxIter=15,
    regParam=0.1,
    coldStartStrategy="drop"
)

model = als.fit(train_data)

print("Evaluating model...")
predictions = model.transform(test_data)

evaluator = RegressionEvaluator(
    metricName="rmse",
    labelCol="rating",
    predictionCol="prediction"
)

rmse = evaluator.evaluate(predictions)
print("\nRMSE on test set:", rmse, "\n")

print("Example recommendations:")
some_users = ratings.select("user_id").distinct().limit(5)
recommendations = model.recommendForUserSubset(some_users, 10)
recommendations.show(truncate=False)

spark.stop()
print("Finished.")
