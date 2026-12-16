#!/bin/bash
docker exec mlperf_rl_633579 bash -c 'pkill -9 -f sglang.launch_server; sleep 8; rocm-smi --showmemuse | grep "VRAM%" | head -8'
L=/mnt/m2m_nobackup/yuankach-mlperf/models; mkdir -p $L
t0=$(date +%s); cp -r /shared_inference/yuankach/mlperf-rl/models/Qwen3.5-35B-A3B $L/; echo "staged in $(( $(date +%s)-t0 ))s"; du -sh $L/Qwen3.5-35B-A3B
