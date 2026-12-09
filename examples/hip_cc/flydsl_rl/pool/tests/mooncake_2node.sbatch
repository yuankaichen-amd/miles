#!/bin/bash
# Two-node Mooncake RDMA test, 8 GPU pairs at once (pool weight sync). Isolated: no Ray, no grader.
#   sbatch mooncake_2node.sbatch            (MC_NICS=mlx5_0,...: one NIC per local rank; MC_NICS=auto lets Mooncake pick)
# Auto picks the front-end mlx5_1 / GID-less mlx5_6 for some ranks and cross-rail handshakes fail; the
# default is the rail NIC on each GPU's PCIe switch (useocp MI300X, GPU order by PCI bus).
#SBATCH --job-name=pool-mooncake
#SBATCH --partition=amd-arad-burst
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:mi300x:8
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --output=/shared_inference/yuankach/glm53/logs/pool-tests/%x-%j.out
set -uo pipefail
IMAGE=${IMAGE:-rocm/sgl-dev:miles-rocm10-mi30x-20261001}
MILES=${CC_MILES_DIR:-/home/yuankach/hip-cc/miles-flydsl-fast}
MC=${MC_PYDEPS:-/shared_inference/yuankach/glm53/pydeps/mooncake-rocm-0.3.14}
MC_NICS=${MC_NICS:-mlx5_0,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_7,mlx5_8,mlx5_9}
[ "${MC_NICS}" = auto ] && MC_NICS=
export RDV=/shared_inference/yuankach/glm53/debug/pool-tests/mc-${SLURM_JOB_ID}
mkdir -p "${RDV}"
echo "nodes ${SLURM_JOB_NODELIST} mooncake ${MC} nics ${MC_NICS:-auto}"
srun --ntasks-per-node=1 bash -c '
  N=pool_mc_${SLURM_JOB_ID}
  docker rm -f $N >/dev/null 2>&1
  docker run --rm --name $N --user root --network host --ipc host \
    --device=/dev/kfd --device=/dev/dri --device=/dev/infiniband --group-add video --group-add render \
    --cap-add=IPC_LOCK --ulimit memlock=-1 --security-opt seccomp=unconfined \
    -e RDV='"${RDV}"' -e MC_NICS='"${MC_NICS:-}"' -e MC_GID_INDEX=${MC_GID_INDEX:-3} \
    -e MC_TEST_BYTES=${MC_TEST_BYTES:-4294967296} -e PYTHONPATH='"${MC}"' \
    -v /shared_inference:/shared_inference -v /home/yuankach:/home/yuankach \
    -w '"${MILES}"'/examples/hip_cc/flydsl_rl/pool/tests '"${IMAGE}"' bash -c "
      python3 -c \"import mooncake, mooncake.engine as e; print(\\\"$(hostname) mooncake\\\", mooncake.__file__)\"
      for r in 0 1 2 3 4 5 6 7; do python3 mooncake_p2p_test.py ${SLURM_NODEID} \$r & done; wait"'
rc=$?
rm -rf "${RDV}"
exit ${rc}
