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
# Qwen3.8-27B on the FlyDSL trainer stack (the GLM-5.3 run's image, Primus checkout and SGLang tree), one node:
#   convert   HF -> torch_dist with this Miles checkout (8 GPUs)
#   logits    Megatron vs HF on packed short prompts, through --primus-config and without it (1 GPU each)
#   export    torch_dist -> HF (tools/convert_torch_dist_to_hf.py), then a tensor-by-tensor compare with the original
#   serve     SGLang (SGLANG_DIR) serves the exported checkpoint at TP4 / 128K; prompt logprobs vs HF and Megatron
# Each step logs and the job goes on after a failure; results land in ${OUT}. STEPS selects a subset.
set -uo pipefail
QW=/shared_inference/yuankach/qwen38-rl
MILES=${MILES:-/home/yuankach/hip-cc/miles-qwen38}
export SHARED_ROOT=/shared_inference/yuankach/glm53
export SHARED_CKPT=${QW}/models/Qwen3.8-27B CKPT_MODE=local
export CNAME=qwen38_val_${SLURM_JOB_ID}
source /home/yuankach/Miles-Primus/scripts/env.sh
SGLANG_DIR=${SGLANG_DIR:-/home/yuankach/Miles-Primus/sglang-yk/python}
L=${LOCAL_ROOT}/qwen38
HF=${STAGED_CKPT}
TD=${L}/Qwen3.8-27B_torch_dist
RT=${L}/Qwen3.8-27B_roundtrip_hf
OUT=${QW}/validate/${SLURM_JOB_ID}
STEPS=${STEPS:-convert logits export compare serve}
mkdir -p "${OUT}"
echo "== $(date -u +%FT%TZ) job ${SLURM_JOB_ID} on $(hostname); image ${IMAGE}; miles ${MILES} @ $(git -C "${MILES}" rev-parse --short HEAD); primus ${PRIMUS_DIR} @ $(git -C "${PRIMUS_DIR}" rev-parse --short HEAD)"

cleanup() { docker rm -f "${CNAME}" >/dev/null 2>&1 || true; }
trap cleanup EXIT
srun --ntasks=1 bash /home/yuankach/Miles-Primus/scripts/node_setup.sh || { echo "node setup failed"; exit 1; }
docker exec "${CNAME}" ray stop --force >/dev/null 2>&1 || true
docker exec "${CNAME}" bash "${QW}/scripts/patch_fla_gfx942.sh"

ENV="cd ${MILES}; export PYTHONPATH=/root/Megatron-LM:${MILES}:${PRIMUS_DIR} PRIMUS_PATH=${PRIMUS_DIR} PRIMUS_WORKSPACE=${OUT}/primus \
  QWEN38_TOKENIZER=${HF} CUDA_DEVICE_MAX_CONNECTIONS=1 TRITON_CACHE_DIR=${TRITON_CACHE_DIR} HF_HUB_OFFLINE=1; \
  MODEL_ARGS=\$(python3 miles/utils/external_utils/model_args_utils.py qwen3.8-27B)"
run() {  # run <step> <command run in the container>
  local name=$1; shift
  case " ${STEPS} " in *" ${name} "*) ;; *) echo "== skip ${name}"; return 0 ;; esac
  echo "== $(date -u +%FT%TZ) ${name}"
  docker exec "${CNAME}" bash -c "${ENV}; $*" > "${OUT}/${name}.log" 2>&1
  local rc=$?
  echo "== $(date -u +%FT%TZ) ${name} rc=${rc}"; tail -40 "${OUT}/${name}.log"
  echo "${name} ${rc}" >> "${OUT}/status.txt"
  return ${rc}
}

run convert "rm -rf ${TD}; torchrun --nproc-per-node 8 tools/convert_hf_to_torch_dist.py \$MODEL_ARGS --hf-checkpoint ${HF} --save ${TD}"

run logits "HIP_VISIBLE_DEVICES=0 torchrun --nproc-per-node 1 examples/primus/qwen3.8/check_logits_vs_hf.py \$MODEL_ARGS \
    --hf-checkpoint ${HF} --load ${TD} --primus-config examples/primus/qwen3.8-27B-bf16-rl.yaml --primus-path ${PRIMUS_DIR} \
    --attention-backend flash --no-gradient-accumulation-fusion \
    --out ${OUT}/logits_primus.json --save-token-logprobs ${OUT}/token_logprobs.pt \
  && HIP_VISIBLE_DEVICES=1 torchrun --nproc-per-node 1 --master-port 29511 examples/primus/qwen3.8/check_logits_vs_hf.py \$MODEL_ARGS \
    --hf-checkpoint ${HF} --load ${TD} --attention-backend flash --out ${OUT}/logits_plain.json"

run export "rm -rf ${RT}; python3 tools/convert_torch_dist_to_hf.py --input-dir ${TD}/release --output-dir ${RT} \
    --origin-hf-dir ${HF} --vocab-size 248320 -f"

run compare "python3 examples/primus/qwen3.8/compare_hf_checkpoints.py ${HF} ${RT} --out ${OUT}/roundtrip.json"

run serve "export PYTHONPATH=${SGLANG_DIR}:\${PYTHONPATH} SGLANG_USE_AITER=1 HIP_VISIBLE_DEVICES=4,5,6,7; \
  python3 -m sglang.launch_server --model-path ${RT} --tp 4 --language-model-only --context-length 131072 \
    --mem-fraction-static 0.8 --attention-backend triton --port 30111 --host 127.0.0.1 --trust-remote-code \
    > ${OUT}/sglang_server.log 2>&1 & SPID=\$!
  for i in \$(seq 1 180); do curl -sf http://127.0.0.1:30111/health >/dev/null && break; sleep 10; done
  grep -E 'max_total_num_tokens|mamba|KV Cache|max_running' ${OUT}/sglang_server.log | tail -8
  python3 examples/primus/qwen3.8/check_sglang_serve.py --url http://127.0.0.1:30111 \
    --token-logprobs ${OUT}/token_logprobs.pt --out ${OUT}/serve.json; rc=\$?; kill \$SPID; exit \$rc"

# The torch_dist is the trainer's --ref-load; keep a copy on NFS for multi-node runs.
if grep -q "^convert 0" "${OUT}/status.txt" 2>/dev/null && [ "${KEEP_TORCH_DIST:-1}" = 1 ]; then
  echo "== $(date -u +%FT%TZ) copy torch_dist to ${QW}/models/Qwen3.8-27B_torch_dist_flydsl"
  rm -rf "${QW}/models/Qwen3.8-27B_torch_dist_flydsl.tmp"
  cp -r "${TD}" "${QW}/models/Qwen3.8-27B_torch_dist_flydsl.tmp" && rm -rf "${QW}/models/Qwen3.8-27B_torch_dist_flydsl" \
    && mv "${QW}/models/Qwen3.8-27B_torch_dist_flydsl.tmp" "${QW}/models/Qwen3.8-27B_torch_dist_flydsl"
fi
echo "== $(date -u +%FT%TZ) done"; cat "${OUT}/status.txt"
