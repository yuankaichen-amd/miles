#!/bin/bash
# Each node reads its own 1/16 of the 397B shards in parallel for up to 120s; prints GB read.
M=/shared_nfs/yuankach/mlperf-rl/models/qwen35-397b-a17b
mapfile -t F < <(ls $M/model.safetensors-*.safetensors | awk -v n=$SLURM_NODEID 'NR%16==n')
t0=$(date +%s)
for f in "${F[@]}"; do (timeout -s INT 90 dd if=$f of=/dev/null bs=16M 2>&1 | grep -o "[0-9]* bytes" | head -1) & done | awk -v h=$(hostname) -v t0=$t0 '{s+=$1} END{printf "%s %.1f GB in %ds\n", h, s/1e9, systime()-t0}'
