#!/bin/bash
# One-GPU component test in the miles image (isolated; no grader, no Ray).
#   sbatch run_gpu1_test.sbatch "<bash command run in examples/hip_cc>"
#SBATCH --job-name=pool-gpu1-test
#SBATCH --partition=amd-arad-burst
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --time=00:45:00
#SBATCH --output=/shared_inference/yuankach/glm53/logs/pool-tests/%x-%j.out
set -uo pipefail
IMAGE=${IMAGE:-rocm/sgl-dev:miles-rocm10-mi30x-20261001}
MILES=${CC_MILES_DIR:-/home/yuankach/hip-cc/miles-flydsl-fast}
SCRATCH=/shared_inference/yuankach/glm53/debug/pool-tests/${SLURM_JOB_ID}
mkdir -p "${SCRATCH}"
NAME=pool_gpu1_${SLURM_JOB_ID}
trap 'docker rm -f "${NAME}" >/dev/null 2>&1 || true' EXIT
GPU=${SLURM_JOB_GPUS:-${CUDA_VISIBLE_DEVICES:-0}}
echo "node $(hostname) gpu ${GPU} image ${IMAGE} cmd: $*"
docker run --rm --name "${NAME}" --network host --ipc=host \
  --device=/dev/kfd --device=/dev/dri --group-add video --group-add render \
  -e HIP_VISIBLE_DEVICES="${GPU}" -e SCRATCH="${SCRATCH}" -e PYTHONPATH="${MILES}:${MILES}/examples/hip_cc" \
  -v /shared_inference:/shared_inference -v /home/yuankach:/home/yuankach \
  -w "${MILES}/examples/hip_cc" "${IMAGE}" bash -lc "$*"
rc=$?
rm -rf "${SCRATCH}"
exit ${rc}
