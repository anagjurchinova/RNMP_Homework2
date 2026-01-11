from pyspark.sql import SparkSession
from pyspark.sql.functions import col
from pyspark.ml.recommendation import ALS
from pyspark.ml.evaluation import RegressionEvaluator

from utils import download_movielens

spark = (
    SparkSession.builder
    .appName("ALS Hyperparameter Tuning")
    .master("local[*]")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

print("Loading dataset...")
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

train_data, test_data = ratings.randomSplit([0.8, 0.2], seed=42)

evaluator = RegressionEvaluator(
    metricName="rmse",
    labelCol="rating",
    predictionCol="prediction"
)

ranks = [10, 20, 40]
reg_params = [0.01, 0.05, 0.1]

results = []

print("\nStarting hyperparameter tuning...\n")

for rank in ranks:
    for reg in reg_params:
        print(f"Training ALS with rank={rank}, regParam={reg}")

        als = ALS(
            userCol="user_id",
            itemCol="movie_id",
            ratingCol="rating",
            rank=rank,
            regParam=reg,
            maxIter=10,
            coldStartStrategy="drop"
        )

        model = als.fit(train_data)
        predictions = model.transform(test_data)
        rmse = evaluator.evaluate(predictions)

        results.append((rank, reg, rmse))
        print(f"   -> RMSE = {rmse}\n")

print("\nResults:")
print("rank | regParam | RMSE")

for r, reg, rmse in sorted(results, key=lambda x: x[2]):
    print(f"{r:>4} | {reg:>8} | {rmse:.4f}")

spark.stop()