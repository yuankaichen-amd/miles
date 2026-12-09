#!/bin/bash
# CPU-only test runner in the miles image: no GPUs, a slice of one burst node.
#   sbatch run_cpu_tests.sbatch "python3 flydsl_rl/pool/tests/test_durable_buffer.py"
#SBATCH --job-name=pool-cpu-tests
#SBATCH --partition=amd-arad-burst
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=none
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=/shared_inference/yuankach/glm53/logs/pool-tests/%x-%j.out
set -euo pipefail
IMAGE=${IMAGE:-rocm/sgl-dev:miles-rocm10-mi30x-20261001}
MILES=${CC_MILES_DIR:-/home/yuankach/hip-cc/miles-flydsl-fast}
SCRATCH=/shared_inference/yuankach/glm53/debug/pool-tests/${SLURM_JOB_ID}
mkdir -p "${SCRATCH}"
NAME=pool_tests_${SLURM_JOB_ID}
trap 'docker rm -f "${NAME}" >/dev/null 2>&1 || true' EXIT
echo "node $(hostname) image ${IMAGE} cmd: $*"
docker run --rm --name "${NAME}" --user "$(id -u):$(id -g)" --network host --cpus 16 \
  -e HOME=/tmp -e USER="$(id -un)" -e LOGNAME="$(id -un)" -e TMPDIR="${SCRATCH}" -e PYTHONPATH="${MILES}:${MILES}/examples/hip_cc" \
  -v /shared_inference:/shared_inference -v /home/yuankach:/home/yuankach \
  -w "${MILES}/examples/hip_cc" "${IMAGE}" bash -lc "$*"
rc=$?
rm -rf "${SCRATCH}"
exit ${rc}
