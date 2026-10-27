#!/usr/bin/env bash
# usage: scripts/thermal_guard.sh [max_c=97]   stops the (resumable) sim collection if the GPU stays >= max_c for two 10 s polls
cd "$(dirname "$0")/.."
MAX=${1:-97}; hot=0
while pgrep -f "^(/usr/bin/)?bash scripts/collect_sim\.sh" >/dev/null; do
  t=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits)
  [ "$t" -ge "$MAX" ] && hot=$((hot + 1)) || hot=0
  if [ $hot -ge 2 ]; then
    echo "$(date +%H:%M:%S) GPU ${t}C >= ${MAX}C, stopping collection"
    pkill -f "[c]ollect_sim.sh"; pkill -f "[s]rc.collect.fsds_capture"
    for p in 41451 41452 41453 41454; do scripts/sim.sh stop $p; done; exit 1
  fi
  sleep 10
done
