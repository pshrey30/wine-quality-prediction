FROM python:3.10-slim

WORKDIR /app

# Install Java (use default-jdk-headless for Debian/Ubuntu-based slim images)
RUN apt-get update && \
    apt-get install -y default-jdk-headless && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY wine_predict.py .
COPY wine_lr_model ./wine_lr_model

ENTRYPOINT ["python", "wine_predict.py"]
