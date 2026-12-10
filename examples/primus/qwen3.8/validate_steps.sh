#!/bin/bash
# Qwen3.8-27B validation steps, run inside the training container on one 8-GPU node. Cluster-neutral: the caller
# (validate_qwen38.sbatch on useocp, or a manual docker exec on Crusoe) sets the paths.
#   HF          Qwen3.8-27B HF checkpoint (ideally on local NVMe)
#   WORK        local scratch for the converted checkpoints (needs ~110 GB)
#   OUT         results directory (logs, *.json, status.txt)
#   MILES       this Miles checkout; PRIMUS_DIR the Primus checkout; SGLANG_DIR the SGLang python tree to serve with
#   STEPS       subset of: probe convert logits export compare serve (default: all)
#   TD          torch_dist to write (convert) and read (default ${WORK}/Qwen3.8-27B_torch_dist)
#   TOKEN_LOGPROBS  per-token HF/Megatron logprobs from the logits step, for serve (default ${OUT}/token_logprobs.pt)
# Steps:
#   probe     GPU arch and LDS, fla CP autotune patch (per arch), which fla CP configs fit
#   convert   HF -> torch_dist with this Miles checkout (8 GPUs)
#   logits    Megatron vs HF on packed short prompts, through --primus-config and without it (1 GPU each)
#   export    torch_dist -> HF (tools/convert_torch_dist_to_hf.py)
#   compare   tensor-by-tensor compare of the export with the original
#   serve     SGLang serves the export (plus the original's vision/MTP tensors, which the export drops) at TP4 / 128K;
#             prompt logprobs vs HF and Megatron
# Each step logs to ${OUT}/<step>.log and appends "<step> <rc>" to ${OUT}/status.txt; later steps still run.
set -uo pipefail
: "${HF:?}" "${WORK:?}" "${OUT:?}" "${MILES:?}" "${PRIMUS_DIR:?}" "${SGLANG_DIR:?}"
STEPS=${STEPS:-probe convert logits export compare serve}
TD=${TD:-${WORK}/Qwen3.8-27B_torch_dist}
RT=${WORK}/Qwen3.8-27B_roundtrip_hf
TOKEN_LOGPROBS=${TOKEN_LOGPROBS:-${OUT}/token_logprobs.pt}
Q=examples/primus/qwen3.8
mkdir -p "${OUT}" "${WORK}"
cd "${MILES}"
export PYTHONPATH=/root/Megatron-LM:${MILES}:${PRIMUS_DIR} PRIMUS_PATH=${PRIMUS_DIR} PRIMUS_WORKSPACE=${OUT}/primus
export QWEN38_TOKENIZER=${HF} CUDA_DEVICE_MAX_CONNECTIONS=1 HF_HUB_OFFLINE=1
MODEL_ARGS=$(python3 miles/utils/external_utils/model_args_utils.py qwen3.8-27B)
echo "miles $(git rev-parse --short HEAD) primus $(git -C "${PRIMUS_DIR}" rev-parse --short HEAD) sglang ${SGLANG_DIR}"

run() {  # run <step> <command>
  local name=$1; shift
  case " ${STEPS} " in *" ${name} "*) ;; *) echo "== skip ${name}"; return 0 ;; esac
  echo "== $(date -u +%FT%TZ) ${name}"
  bash -c "$*" > "${OUT}/${name}.log" 2>&1
  local rc=$?
  echo "== $(date -u +%FT%TZ) ${name} rc=${rc}"; tail -40 "${OUT}/${name}.log"
  echo "${name} ${rc}" >> "${OUT}/status.txt"
}

run probe "bash ${Q}/patch_fla_cp_autotune.sh && HIP_VISIBLE_DEVICES=0 python3 ${Q}/probe_fla_cp_lds.py"

run convert "rm -rf ${TD}; torchrun --nproc-per-node 8 tools/convert_hf_to_torch_dist.py ${MODEL_ARGS} --hf-checkpoint ${HF} --save ${TD}"

run logits "HIP_VISIBLE_DEVICES=0 torchrun --nproc-per-node 1 ${Q}/check_logits_vs_hf.py ${MODEL_ARGS} \
    --hf-checkpoint ${HF} --load ${TD} --primus-config examples/primus/qwen3.8-27B-bf16-rl.yaml --primus-path ${PRIMUS_DIR} \
    --attention-backend flash --no-gradient-accumulation-fusion \
    --out ${OUT}/logits_primus.json --save-token-logprobs ${OUT}/token_logprobs.pt \
  && HIP_VISIBLE_DEVICES=1 torchrun --nproc-per-node 1 --master-port 29511 ${Q}/check_logits_vs_hf.py ${MODEL_ARGS} \
    --hf-checkpoint ${HF} --load ${TD} --attention-backend flash --out ${OUT}/logits_plain.json"

run export "rm -rf ${RT}; python3 tools/convert_torch_dist_to_hf.py --input-dir ${TD}/release --output-dir ${RT} \
    --origin-hf-dir ${HF} --vocab-size 248320 -f"

run compare "python3 ${Q}/compare_hf_checkpoints.py ${HF} ${RT} --out ${OUT}/roundtrip.json"

run serve "python3 ${Q}/assemble_serve_dir.py --export ${RT} --origin ${HF} --out ${RT}_serve || exit 1
  export PYTHONPATH=${SGLANG_DIR}:\${PYTHONPATH} SGLANG_USE_AITER=1 HIP_VISIBLE_DEVICES=4,5,6,7
  python3 -m sglang.launch_server --model-path ${RT}_serve --tp 4 --context-length 131072 \
    --mem-fraction-static 0.8 --attention-backend triton --port 30111 --host 127.0.0.1 --trust-remote-code \
    > ${OUT}/sglang_server.log 2>&1 & SPID=\$!
  for i in \$(seq 1 180); do curl -sf http://127.0.0.1:30111/health >/dev/null && break; kill -0 \$SPID || exit 1; sleep 10; done
  grep -E 'max_total_num_tokens|mamba|KV Cache|max_running' ${OUT}/sglang_server.log | tail -8
  python3 ${Q}/check_sglang_serve.py --url http://127.0.0.1:30111 --token-logprobs ${TOKEN_LOGPROBS} \
    --out ${OUT}/serve.json; rc=\$?; kill \$SPID; exit \$rc"

echo "== $(date -u +%FT%TZ) done"; cat "${OUT}/status.txt"
