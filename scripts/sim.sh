#!/usr/bin/env bash
# usage: scripts/sim.sh start <Map> [port] | stop [port]   (one FSDS instance per RPC port)
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
pid_on() { ss -ltnpH "sport = :$1" | grep -o 'pid=[0-9]*' | cut -d= -f2 | head -1; }
case $1 in
  start) PORT=${3:-41451}; D="$ROOT/run/fsds_$PORT"; mkdir -p "$D"
         sed "s/\"SettingsVersion\": 1.2,/\"SettingsVersion\": 1.2, \"ApiServerPort\": $PORT,/" "$ROOT/configs/fsds/settings.json" > "$D/settings.json"
         (cd "$D" && exec ~/FSDS.sh "/Game/$2" -windowed -ResX=320 -ResY=180 > "$ROOT/logs/fsds_sim_$PORT.log" 2>&1) &
         for i in $(seq 180); do [ -n "$(pid_on $PORT)" ] && exit 0; sleep 1; done
         echo "sim on $PORT failed to start, see logs/fsds_sim_$PORT.log" >&2; exit 1 ;;
  stop)  PORT=${2:-41451}; p=$(pid_on $PORT); [ -n "$p" ] && kill "$p"; while [ -n "$(pid_on $PORT)" ]; do sleep 1; done ;;
esac
