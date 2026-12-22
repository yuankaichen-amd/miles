#!/bin/bash
# One task per stage node (on_hosts $STAGE_NODES from env.sh): HF -> torch_dist for Qwen3.5-397B-A17B, PP4 x EP8 (one 15-layer stage per node),
# reading the per-stage slice that stage_397b_slice.sh copied to local NVMe (NFS random reads are too slow).
set -euo pipefail
source /shared_nfs/yuankach/mlperf-rl/scripts/env.sh
HF=${HF:-/mnt/m2m_nobackup/yuankach-mlperf/models/Qwen3.5-397B-A17B}
DST=${ROOT}/models/Qwen3.5-397B-A17B_torch_dist
# STAGE_NODES: the comma-separated hosts, in PP-stage order, that stage_397b_slice.sh staged.
IFS=, read -r -a NODES <<<"${STAGE_NODES:?export STAGE_NODES}"
NNODES=${#NODES[@]}
for i in "${!NODES[@]}"; do [ "${NODES[$i]%%.*}" = "$(hostname -s)" ] && RANK=$i; done
[ -n "${RANK:-}" ] || { echo "$(hostname -s) is not in STAGE_NODES=${STAGE_NODES}"; exit 1; }
HEAD=${NODES[0]}
HEAD_IP=$(ip_of ${HEAD})
PP=${PP:-${NNODES}}
EP=$(( NNODES * 8 / PP ))
docker exec -e NCCL_SOCKET_IFNAME=${SOCKET_IFNAME} -e GLOO_SOCKET_IFNAME=${SOCKET_IFNAME} \
  -e NCCL_IB_HCA=${IB_HCA} -e NCCL_IB_GID_INDEX=${IB_GID_INDEX} -e NCCL_CROSS_NIC=${NCCL_CROSS_NIC} \
  -e NCCL_PXN_DISABLE=${NCCL_PXN_DISABLE} -e NCCL_P2P_PXN_LEVEL=${NCCL_P2P_PXN_LEVEL} \
  -e NCCL_DEBUG=${NCCL_DEBUG:-INFO} -e NCCL_DEBUG_SUBSYS=${NCCL_DEBUG_SUBSYS:-INIT,NET} \
  ${NCCL_DMABUF_ENABLE:+-e NCCL_DMABUF_ENABLE=${NCCL_DMABUF_ENABLE}} \
  ${CNAME} bash -c "
  cd ${MILES_DIR}
  read -r -a MODEL_ARGS <<<\"\$(python3 -c \"from miles.utils.external_utils.model_args_utils import load_model_args; print(load_model_args('qwen3.5-397B-A17B'))\")\"
  torchrun --nproc-per-node 8 --nnodes ${NNODES} --node-rank ${RANK} --master-addr ${HEAD_IP} --master-port 23456 \
    tools/convert_hf_to_torch_dist.py \"\${MODEL_ARGS[@]}\" \
    --hf-checkpoint ${HF} --save ${DST} \
    --pipeline-model-parallel-size ${PP} --expert-model-parallel-size ${EP} --expert-tensor-parallel-size 1
" 2>&1 | sed "s/^/[n${RANK}] /"
