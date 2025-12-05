# Wine Quality Prediction in AWS

## Overview

This project demonstrates a parallel ML application using Apache Spark on AWS. It includes:

1. Parallel training of a wine quality prediction model on EMR.
2. A prediction application on a single EC2 instance (without Docker).
3. A Dockerized prediction app that runs on EC2 and prints F1 score.

---

## GitHub Repository

- GitHub Repository Link: `https://github.com/<your-username>/wine-quality-prediction`

## DockerHub Repository

- DockerHub Repository Link: `https://hub.docker.com/r/<your-docker-user>/wine-quality-prediction`

---

## Features

- Parallel model training on EMR using Spark MLlib.
- Single-EC2 prediction application using the trained model.
- Docker image for portable prediction.
- Performance evaluation via F1 score.

---

## Architecture

### Components

**S3 Bucket**

Stores datasets and the trained model.


**EMR Cluster for Training**

- EMR with Spark installed.
- Reads training data from S3.
- Saves model to: `s3://shreypatel-wine-dataset /wine_lr_model`.

**EC2 Instance for Prediction**

- Used for:
  - Non-Docker prediction (`python3 wine_predict.py ...`)
  - Docker-based prediction (`docker run ...`)

---

## Setup Instructions

### Step 1: S3 Bucket Configuration

1. Create an S3 bucket,
2. Upload:
   - `TrainDataset.csv`
   - `ValidationDataset.csv`

### Step 2: Model Training in Parallel (EMR)

1. Launch EMR with Spark.
2. Put `wine_quality_pipeline.py` on EMR (or S3).
3. Run on EMR master:
spark-submit wine_quality_pipeline.py


4. Confirm `wine_lr_model/` appears in S3.

---

### Step 3: Prediction Without Docker (Single EC2)

1. Launch an EC2 instance (Amazon Linux, ≥20 GB disk).
2. Install dependencies:

sudo yum update -y
sudo yum install -y java-11-amazon-corretto python3 python3-pip awscli
python3 -m pip install --user pyspark numpy

3. Copy validation CSV from your laptop:
scp -i /path/to/key.pem ValidationDataset.csv ec2-user@<ec2-public-dns>:~/

4. Run prediction:
python3 wine_predict.py ValidationDataset.csv



---

### Step 4: Prediction With Docker

#### Build Image (locally)

From the project folder:

docker build -t wine-quality-predictor .


#### Run Locally

From folder containing `ValidationDataset.csv`:

docker run --rm -v "${PWD}:/data" wine-quality-predictor /data/ValidationDataset.csv


#### Push to DockerHub

docker tag wine-quality-predictor <your-docker-user>/wine-quality-predictor:latest
docker push <your-docker-user>/wine-quality-predictor:latest



#### Run on EC2

On EC2 with Docker installed and CSV in `/home/ec2-user`:


docker pull <your-docker-user>/wine-quality-predictor:latest

docker run --rm
-v /home/ec2-user:/data
<your-docker-user>/wine-quality-predictor:latest
/data/TestDataset.csv



---

## Summary

- Train model on EMR and save to S3.
- Copy model + test CSV to a single EC2 instance.
- Run `wine_predict.py` directly or via Docker to get the F1 score.





