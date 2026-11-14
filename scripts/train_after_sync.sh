#!/bin/bash
# Waits for the data rsyncs to the GPU box to finish, then runs the train stage (remote fit + local MLflow logging).
while pgrep -f '^rsync -a -e ssh' > /dev/null; do sleep 30; done
grep -q 'exit [1-9]' logs/rsync.out && grep 'parts/p' logs/rsync.out | grep -qv 'exit 0' && { echo "rsync failed"; exit 1; }
env -u PYTHONPATH PYTHONNOUSERSITE=1 MLFLOW_DISABLE_AGENT_HINT=1 PUSHGATEWAY_URL=${PUSHGATEWAY_URL:-localhost:9091} PATH=$HOME/miniconda3/envs/ml_lab/bin:$PATH dvc repro train
