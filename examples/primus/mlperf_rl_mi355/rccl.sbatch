#!/bin/bash
#SBATCH --job-name=mlperf-rl-rccl
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --time=01:00:00
#SBATCH --output=/shared_nfs/yuankach/mlperf-rl/logs/rccl-%j.out
# RCCL over the Pollara NICs inside the run container: tools/rccl_bench.py on 1 node (XGMI) and on all nodes.
set -uo pipefail
source /shared_nfs/yuankach/mlperf-rl/scripts/env.sh
echo "=== start $(date -u) $(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd' ')"
srun --ntasks-per-node=1 bash ${ROOT}/scripts/start_container.sh
HEAD=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
export NODE_IPS="$(job_node_ips)"; HEAD_IP=$(ip_of $HEAD); echo "$NODE_IPS"
NENV="-e NCCL_IB_HCA=${IB_HCA} -e NCCL_IB_GID_INDEX=${IB_GID_INDEX} -e NCCL_SOCKET_IFNAME=${SOCKET_IFNAME} \
  -e GLOO_SOCKET_IFNAME=${SOCKET_IFNAME} -e NCCL_DEBUG=${NCCL_DEBUG:-INFO} -e NCCL_DEBUG_SUBSYS=INIT,NET \
  -e NCCL_CROSS_NIC=${NCCL_CROSS_NIC} -e NCCL_PXN_DISABLE=${NCCL_PXN_DISABLE} -e NCCL_P2P_PXN_LEVEL=${NCCL_P2P_PXN_LEVEL}"
echo "=== env: CROSS_NIC=${NCCL_CROSS_NIC} PXN_DISABLE=${NCCL_PXN_DISABLE} P2P_PXN_LEVEL=${NCCL_P2P_PXN_LEVEL}"
echo "=== 1 node"
srun -N1 -n1 -w $HEAD bash -c "docker exec $NENV ${CNAME} torchrun --nproc-per-node 8 ${ROOT}/scripts/tools/rccl_bench.py" \
  2>&1 | grep -v -E "NCCL INFO" | tail -12
echo "=== ${SLURM_NNODES} nodes"
srun --ntasks-per-node=1 bash -c "docker exec $NENV ${CNAME} torchrun --nnodes ${SLURM_NNODES} --node-rank \$SLURM_NODEID \
  --nproc-per-node 8 --master-addr ${HEAD_IP} --master-port 29555 ${ROOT}/scripts/tools/rccl_bench.py" 2>&1 \
  | grep -E "busbw|NET/|Using network|IB_HCA|ionic|Error|error" | sort -u | head -40
srun --ntasks-per-node=1 docker rm -f ${CNAME} >/dev/null 2>&1
echo "=== done $(date -u)"
