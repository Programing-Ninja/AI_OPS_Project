# One image for mlflow server, inference (mlflow models serve, ONNX on CPU) and the gateway; the command differs per compose service.
FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends curl libglib2.0-0 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt
RUN pip install --no-cache-dir prometheus-flask-exporter==0.23.2  # for mlflow server --expose-prometheus
COPY src/ src/
COPY services/ services/
ENV PYTHONPATH=/app PYTHONUNBUFFERED=1 MLFLOW_DISABLE_AGENT_HINT=1
