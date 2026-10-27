#!/usr/bin/env bash
# usage: scripts/collect_sim.sh [Map ...]   (default: collect.sim.maps); one sim instance per map, in parallel
cd "$(dirname "$0")/.."
PY="env -u PYTHONPATH PYTHONNOUSERSITE=1 $HOME/miniconda3/envs/${CONEOPS_ENV:-ml_lab}/bin/python"
MAPS=${*:-$($PY -c "from src.common.config import params; print(*params('collect')['sim']['maps'])")}
port=41451
for m in $MAPS; do
  ( scripts/sim.sh start "$m" $port && sleep 5 && $PY -m src.collect.fsds_capture --map "$m" --port $port && echo "OK $m" || echo "FAIL $m"
    scripts/sim.sh stop $port ) &
  port=$((port + 1)); sleep 20
done
wait
