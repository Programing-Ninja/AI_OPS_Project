#!/usr/bin/env bash
# usage: scripts/resource_guard.sh <pid> [min_avail_mb=700] [max_gpu_c=97]   kills <pid>'s process group before RAM exhaustion or GPU overheating
PID=$1; MIN=${2:-700}; MAX=${3:-97}
while kill -0 "$PID" 2>/dev/null; do
  avail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo); t=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits)
  if [ "$avail" -lt "$MIN" ] || [ "$t" -ge "$MAX" ]; then
    echo "$(date +%H:%M:%S) killing $PID: MemAvailable ${avail}MB (min $MIN), GPU ${t}C (max $MAX)"; kill -TERM -- -"$(ps -o pgid= "$PID" | tr -d ' ')" 2>/dev/null || kill -TERM "$PID"; exit 1
  fi
  sleep 1
done
