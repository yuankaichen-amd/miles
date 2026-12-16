#!/bin/bash
# One task per node (srun -N15): HF -> torch_dist for Qwen3.5-397B-A17B, PP15 x EP8 (one 4-layer stage per node),
# reading the per-stage slice that stage_397b_slice.sh copied to local NVMe (NFS random reads are too slow).
set -euo pipefail
source /shared_inference/yuankach/mlperf-rl/scripts/env.sh
HF=${HF:-/mnt/m2m_nobackup/yuankach-mlperf/models/Qwen3.5-397B-A17B}
DST=${ROOT}/models/Qwen3.5-397B-A17B_torch_dist
# STAGE_NODES: the comma-separated hosts, in PP-stage order, that stage_397b_slice.sh staged.
IFS=, read -r -a NODES <<<"${STAGE_NODES:?export STAGE_NODES}"
NNODES=${#NODES[@]}
for i in "${!NODES[@]}"; do [ "${NODES[$i]}" = "$(hostname)" ] && RANK=$i; done
HEAD=${NODES[0]}
HEAD_IP=$(getent ahostsv4 ${HEAD} | awk 'NR==1{print $1}')
PP=${PP:-15}
EP=$(( NNODES * 8 / PP ))
docker exec -e NCCL_SOCKET_IFNAME=${SOCKET_IFNAME} -e GLOO_SOCKET_IFNAME=${SOCKET_IFNAME} \
  -e NCCL_IB_HCA=mlx5_0,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_7,mlx5_8,mlx5_9 -e NCCL_IB_GID_INDEX=3 \
  ${CNAME} bash -c "
  cd ${MILES_DIR}
  read -r -a MODEL_ARGS <<<\"\$(python3 -c \"from miles.utils.external_utils.model_args_utils import load_model_args; print(load_model_args('qwen3.5-397B-A17B'))\")\"
  torchrun --nproc-per-node 8 --nnodes ${NNODES} --node-rank ${RANK} --master-addr ${HEAD_IP} --master-port 23456 \
    tools/convert_hf_to_torch_dist.py \"\${MODEL_ARGS[@]}\" \
    --hf-checkpoint ${HF} --save ${DST} \
    --pipeline-model-parallel-size ${PP} --expert-model-parallel-size ${EP} --expert-tensor-parallel-size 1
" 2>&1 | sed "s/^/[n${RANK}] /"
