from pyspark.sql import SparkSession
from pyspark.sql.functions import col
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

def clean_cols(df):
    # Strip extra quotes and spaces from column names
    for old in df.columns:
        new = old.replace('"', "").strip()
        df = df.withColumnRenamed(old, new)
    return df

def main():
    # 1. Spark session
    spark = SparkSession.builder.appName("WineQualityParallelTraining").getOrCreate()

    # 2. S3 paths
    bucket = "shreypatel-wine-dataset"   # change if your bucket name is different
    train_path = f"s3://{bucket}/TrainingDataset.csv"
    val_path   = f"s3://{bucket}/ValidationDataset.csv"

    # 3. Load CSVs
    raw_train = spark.read.csv(train_path, header=True, sep=";", inferSchema=True)
    raw_val   = spark.read.csv(val_path,   header=True, sep=";", inferSchema=True)

    # 4. Clean column names
    training_df   = clean_cols(raw_train)
    validation_df = clean_cols(raw_val)

    # 5. Prepare label column
    training_df   = training_df.withColumn("label", col("quality").cast("double"))
    validation_df = validation_df.withColumn("label", col("quality").cast("double"))

    # 6. Assemble feature vector
    feature_cols = [c for c in training_df.columns if c not in ("quality", "label")]
    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")

    train_data = assembler.transform(training_df).select("features", "label")
    val_data   = assembler.transform(validation_df).select("features", "label")

    # 7. Train logistic regression model
    lr = LogisticRegression(featuresCol="features", labelCol="label", maxIter=50)
    lr_model = lr.fit(train_data)

    # 8. Evaluate on validation set
    predictions = lr_model.transform(val_data)

    acc_eval = MulticlassClassificationEvaluator(
        labelCol="label", predictionCol="prediction", metricName="accuracy"
    )
    accuracy = acc_eval.evaluate(predictions)
    print("Validation accuracy:", accuracy)

    f1_eval = MulticlassClassificationEvaluator(
        labelCol="label", predictionCol="prediction", metricName="f1"
    )
    f1 = f1_eval.evaluate(predictions)
    print("Validation F1:", f1)

    # 9. Save model to S3 for later single-EC2 prediction and Docker use
    model_path = f"s3://{bucket}/wine_lr_model"
    lr_model.write().overwrite().save(model_path)
    print("Model saved to:", model_path)

    # 10. Stop Spark
    spark.stop()

if __name__ == "__main__":
    main()