#!/bin/bash
# GPU serving without containers (ml_lab env): MLflow server :5000, inference :8011 (metrics :9111), gateway :8000, frontend :3000.
# Use when the inference container (CPU ONNX) is too slow; with docker compose running, set INFERENCE_URL=http://host.docker.internal:8011 in .env instead.
cd "$(dirname "$0")/.." && mkdir -p logs
PY="env -u PYTHONPATH PYTHONNOUSERSITE=1 MLFLOW_DISABLE_AGENT_HINT=1 PATH=$HOME/miniconda3/envs/${ENV:-ml_lab}/bin:$PATH"
case $1 in
  stop) for p in 5000 8011 8000 3000; do pid=$(ss -ltnpH "sport = :$p" | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2); [ -n "$pid" ] && kill "$pid"; done ;;
  *)
    curl -sf localhost:5000/health > /dev/null || { nohup $PY mlflow server --backend-store-uri sqlite:///$PWD/mlflow.db --host 0.0.0.0 --port 5000 --allowed-hosts '*' > logs/mlflow_server.out 2>&1 & sleep 8; }
    MLFLOW_TRACKING_URI=http://localhost:5000 METRICS_PORT=9111 nohup $PY mlflow models serve -m models:/coneops@production --env-manager local --host 0.0.0.0 --port 8011 > logs/inference_native.out 2>&1 &
    MLFLOW_TRACKING_URI=http://localhost:5000 INFERENCE_URL=http://localhost:8011 nohup $PY uvicorn services.gateway.app:app --host 0.0.0.0 --port 8000 > logs/gateway_native.out 2>&1 &
    (cd services/frontend && nohup python3 -m http.server 3000 > /dev/null 2>&1 &)
    until curl -sf localhost:8000/health > /dev/null; do sleep 2; done; curl -s localhost:8000/health; echo ;;
esac
