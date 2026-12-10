#!/bin/bash
#SBATCH --job-name=qwen38-validate
#SBATCH --account=amd-rccl-guest
#SBATCH --partition=amd-arad-burst
#SBATCH --qos=low
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:mi300x:8
#SBATCH --exclusive
#SBATCH --time=04:00:00
#SBATCH --output=/shared_inference/yuankach/qwen38-rl/logs/validate-%j.out
# useocp (MI300X) wrapper for validate_steps.sh: the FlyDSL trainer stack's node setup (image, Primus-Turbo wheel,
# SGLang tree from Miles-Primus/scripts/env.sh), the checkpoint staged to local NVMe, then every validation step in
# the run container. Results in /shared_inference/yuankach/qwen38-rl/validate/<job>. STEPS selects a subset.
set -uo pipefail
QW=/shared_inference/yuankach/qwen38-rl
MILES=${MILES:-/home/yuankach/hip-cc/miles-qwen38}
export SHARED_ROOT=/shared_inference/yuankach/glm53
export SHARED_CKPT=${QW}/models/Qwen3.8-27B CKPT_MODE=local
export CNAME=qwen38_val_${SLURM_JOB_ID}
source /home/yuankach/Miles-Primus/scripts/env.sh
SGLANG_DIR=${SGLANG_DIR:-/home/yuankach/Miles-Primus/sglang-yk/python}
WORK=${LOCAL_ROOT}/qwen38
OUT=${QW}/validate/${SLURM_JOB_ID}
mkdir -p "${OUT}"
echo "== $(date -u +%FT%TZ) job ${SLURM_JOB_ID} on $(hostname); image ${IMAGE}"

trap 'docker rm -f "${CNAME}" >/dev/null 2>&1 || true' EXIT
srun --ntasks=1 bash /home/yuankach/Miles-Primus/scripts/node_setup.sh || { echo "node setup failed"; exit 1; }
docker exec "${CNAME}" ray stop --force >/dev/null 2>&1 || true
docker exec -e HF="${STAGED_CKPT}" -e WORK="${WORK}" -e OUT="${OUT}" -e MILES="${MILES}" -e PRIMUS_DIR="${PRIMUS_DIR}" \
  -e SGLANG_DIR="${SGLANG_DIR}" -e TD="${TD:-${WORK}/Qwen3.8-27B_torch_dist}" -e TOKEN_LOGPROBS="${TOKEN_LOGPROBS:-${OUT}/token_logprobs.pt}" -e STEPS="${STEPS:-probe convert logits export compare serve}" \
  -e TRITON_CACHE_DIR="${TRITON_CACHE_DIR}" "${CNAME}" bash "${MILES}/examples/primus/qwen3.8/validate_steps.sh"

# The torch_dist is the trainer's --ref-load; keep a copy on NFS for multi-node runs.
if grep -q "^convert 0" "${OUT}/status.txt" 2>/dev/null && [ "${KEEP_TORCH_DIST:-1}" = 1 ] && [ -z "${TD:-}" ]; then
  D=${QW}/models/Qwen3.8-27B_torch_dist_flydsl
  echo "== $(date -u +%FT%TZ) copy torch_dist to ${D}"
  rm -rf "${D}.tmp" && cp -r "${WORK}/Qwen3.8-27B_torch_dist" "${D}.tmp" && rm -rf "${D}" && mv "${D}.tmp" "${D}"
fi
echo "== $(date -u +%FT%TZ) done"
