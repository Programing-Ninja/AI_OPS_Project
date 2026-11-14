#!/bin/bash
# Host GPU → Prometheus via node-exporter's textfile collector (no GPU in containers, no DCGM): rewrites logs/node_textfile/gpu.prom every 5 s.
cd "$(dirname "$0")/.." && mkdir -p logs/node_textfile
while true; do
  nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw --format=csv,noheader,nounits 2>/dev/null | awk -F', ' '{
    printf "coneops_gpu_util_percent{gpu=\"%s\"} %s\nconeops_gpu_memory_used_mb{gpu=\"%s\"} %s\nconeops_gpu_memory_total_mb{gpu=\"%s\"} %s\nconeops_gpu_temp_c{gpu=\"%s\"} %s\nconeops_gpu_power_w{gpu=\"%s\"} %s\n", $1,$2,$1,$3,$1,$4,$1,$5,$1,$6}' > logs/node_textfile/gpu.prom.tmp && mv logs/node_textfile/gpu.prom.tmp logs/node_textfile/gpu.prom
  sleep 5
done
