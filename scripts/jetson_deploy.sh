#!/bin/bash
# Deploy a model to the Jetson node: copy FP32 ONNX, build an FP16 TensorRT engine on-device (trtexec, ~11 min), benchmark, (re)start the FastAPI node on :8002.
# usage: scripts/jetson_deploy.sh <model.onnx> <tag>   e.g. scripts/jetson_deploy.sh runs/export/candidate_fp32.onnx v2
set -e
ONNX=$1; TAG=${2:-v1}; HOST=${JETSON:-raftar@100.120.20.111}; DIR=coneops_edge
SSH="ssh -o IdentitiesOnly=yes -i $HOME/.ssh/id_ed25519 $HOST"
$SSH "mkdir -p $DIR && cd $DIR && [ -d venv ] || (python3 -m venv --system-site-packages venv && venv/bin/pip install -q 'numpy<2.3' opencv-python-headless fastapi uvicorn python-multipart prometheus_client cuda-python)"
scp -q -o IdentitiesOnly=yes -i $HOME/.ssh/id_ed25519 "$ONNX" $HOST:$DIR/coneops_$TAG.onnx
scp -q -o IdentitiesOnly=yes -i $HOME/.ssh/id_ed25519 "$(dirname "$0")/../services/jetson/app.py" $HOST:$DIR/app.py
$SSH "cd $DIR && /usr/src/tensorrt/bin/trtexec --onnx=coneops_$TAG.onnx --saveEngine=coneops_${TAG}_fp16.engine --fp16 --iterations=500 --warmUp=2000 > trtexec_$TAG.log 2>&1 && grep -E 'Latency: min|Throughput' trtexec_$TAG.log"
$SSH "cd $DIR && (pgrep -f '[u]vicorn app:app' | xargs -r kill) && sleep 1 && ENGINE=coneops_${TAG}_fp16.engine setsid nohup venv/bin/uvicorn app:app --host 0.0.0.0 --port 8002 > node.log 2>&1 < /dev/null & sleep 15 && curl -s localhost:8002/health"
