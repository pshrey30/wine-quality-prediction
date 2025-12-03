import sys
from pyspark.sql import SparkSession
from pyspark.sql.functions import col
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import LogisticRegressionModel
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

def clean_cols(df):
    # Strip extra quotes and spaces from column names
    for old in df.columns:
        new = old.replace('"', "").strip()
        df = df.withColumnRenamed(old, new)
    return df

def main():
    # Expect one argument: path to local test CSV
    if len(sys.argv) != 2:
        print("Usage: python3 wine_predict.py <local_test_csv_path>")
        sys.exit(1)

    test_path = sys.argv[1]

    # Single-machine Spark session
    spark = SparkSession.builder.appName("WineQualitySingleNodePrediction").getOrCreate()

    # Load trained logistic regression model from local directory
    # (copy wine_lr_model folder from S3 to this EC2 once using aws s3 cp --recursive)
    model_path = "wine_lr_model"
    model = LogisticRegressionModel.load(model_path)

    # Read local test CSV (e.g., ValidationDataset.csv or TestDataset.csv)
    raw_test = spark.read.csv(test_path, header=True, sep=";", inferSchema=True)
    test_df = clean_cols(raw_test)

    # Prepare label and features
    test_df = test_df.withColumn("label", col("quality").cast("double"))
    feature_cols = [c for c in test_df.columns if c not in ("quality", "label")]
    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
    test_data = assembler.transform(test_df).select("features", "label")

    # Run prediction
    preds = model.transform(test_data)

    # Compute F1 score (required output)
    evaluator = MulticlassClassificationEvaluator(
        labelCol="label", predictionCol="prediction", metricName="f1"
    )
    f1 = evaluator.evaluate(preds)
    print("Test F1:", f1)

    spark.stop()

if __name__ == "__main__":
    main()