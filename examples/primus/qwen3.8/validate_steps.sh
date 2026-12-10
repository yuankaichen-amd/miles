#!/bin/bash
# Model validation steps (Qwen3.8-27B, Qwen4-35B-A3B), run inside the training container on one 8-GPU node.
# Cluster-neutral: the caller (validate_qwen38.sbatch on useocp, or a manual docker exec on Crusoe) sets the paths.
#   HF          HF checkpoint (ideally on local NVMe)
#   WORK        local scratch for the converted checkpoints (needs ~2.5x the checkpoint size)
#   OUT         results directory (logs, *.json, status.txt)
#   MILES       this Miles checkout; PRIMUS_DIR the Primus checkout; SGLANG_DIR the SGLang python tree to serve with
#   STEPS       subset of: probe hfref convert logits export compare serve (default: all but hfref)
#   MODEL       scripts/models entry (default qwen3.8-27B; qwen4-35B-A3B)
#   PRIMUS_YAML Primus config for the logits step (default examples/primus/${MODEL}-bf16-rl.yaml)
#   EXTRA_MODEL_ARGS  extra Megatron args for convert/logits (Qwen4: the custom model provider)
#   HF_SIDE     directory with a newer transformers for the HF reference (hfref installs HF_SIDE_PKGS into it);
#               when set, logits compares against ${OUT}/hf_logits.pt from the hfref step
#   TD          torch_dist to write (convert) and read (default ${WORK}/${MODEL}_torch_dist)
#   TOKEN_LOGPROBS  per-token HF/Megatron logprobs from the logits step, for serve (default ${OUT}/token_logprobs.pt)
#   SERVE_TP, SERVE_ARGS  SGLang tensor parallel size (4, on GPUs 4-7) and extra server args
# Steps:
#   probe     GPU arch and LDS, fla CP autotune patch (per arch), which fla CP configs fit
#   hfref     install HF_SIDE_PKGS into HF_SIDE (if missing) and save HF reference logits (GPU 2)
#   convert   HF -> torch_dist with this Miles checkout (8 GPUs)
#   logits    Megatron vs HF on packed short prompts, through --primus-config and without it (1 GPU each)
#   export    torch_dist -> HF (tools/convert_torch_dist_to_hf.py)
#   compare   tensor-by-tensor compare of the export with the original
#   serve     SGLang serves the export (plus the original tensors the export drops: vision, MTP, n-gram tables)
#             at 128K; prompt logprobs vs HF and Megatron
# Each step logs to ${OUT}/<step>.log and appends "<step> <rc>" to ${OUT}/status.txt; later steps still run.
set -uo pipefail
: "${HF:?}" "${WORK:?}" "${OUT:?}" "${MILES:?}" "${PRIMUS_DIR:?}" "${SGLANG_DIR:?}"
MODEL=${MODEL:-qwen3.8-27B}
PRIMUS_YAML=${PRIMUS_YAML:-examples/primus/${MODEL}-bf16-rl.yaml}
EXTRA_MODEL_ARGS=${EXTRA_MODEL_ARGS:-}
HF_SIDE=${HF_SIDE:-}
HF_SIDE_PKGS=${HF_SIDE_PKGS:-transformers==5.26.0 tiktoken}
if [ -n "${HF_SIDE}" ]; then
  STEPS=${STEPS:-probe hfref convert logits export compare serve}
else
  STEPS=${STEPS:-probe convert logits export compare serve}
fi
TD=${TD:-${WORK}/${MODEL}_torch_dist}
RT=${WORK}/${MODEL}_roundtrip_hf
TOKEN_LOGPROBS=${TOKEN_LOGPROBS:-${OUT}/token_logprobs.pt}
SERVE_TP=${SERVE_TP:-4}
SERVE_ARGS=${SERVE_ARGS:---attention-backend triton}
Q=examples/primus/qwen3.8
mkdir -p "${OUT}" "${WORK}"
cd "${MILES}"
export PYTHONPATH=/root/Megatron-LM:${MILES}:${PRIMUS_DIR} PRIMUS_PATH=${PRIMUS_DIR} PRIMUS_WORKSPACE=${OUT}/primus
export QWEN38_TOKENIZER=${HF} QWEN4_TOKENIZER=${HF} CUDA_DEVICE_MAX_CONNECTIONS=1 HF_HUB_OFFLINE=1
MODEL_ARGS="$(python3 miles/utils/external_utils/model_args_utils.py "${MODEL}") ${EXTRA_MODEL_ARGS}"
VOCAB=$(python3 -c "import json; c = json.load(open('${HF}/config.json')); print(c.get('text_config', c)['vocab_size'])")
HF_REF_ARGS=""
[ -n "${HF_SIDE}" ] && HF_REF_ARGS="--hf-logits ${OUT}/hf_logits.pt"
echo "miles $(git rev-parse --short HEAD) primus $(git -C "${PRIMUS_DIR}" rev-parse --short HEAD) sglang ${SGLANG_DIR} model ${MODEL}"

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

# The side install holds only the packages it is given (no deps): torch, safetensors, tokenizers etc. come from the
# container, so the reference runs on the same torch as the trainer.
run hfref "[ -d ${HF_SIDE}/transformers ] || pip install --no-deps --target ${HF_SIDE} ${HF_SIDE_PKGS} || exit 1
  PYTHONPATH=${HF_SIDE} HIP_VISIBLE_DEVICES=2 python3 ${Q}/hf_reference_logits.py --hf-checkpoint ${HF} \
    --out ${OUT}/hf_logits.pt"

run convert "rm -rf ${TD}; torchrun --nproc-per-node 8 tools/convert_hf_to_torch_dist.py ${MODEL_ARGS} --hf-checkpoint ${HF} --save ${TD}"

run logits "HIP_VISIBLE_DEVICES=0 torchrun --nproc-per-node 1 ${Q}/check_logits_vs_hf.py ${MODEL_ARGS} \
    --hf-checkpoint ${HF} --load ${TD} --primus-config ${PRIMUS_YAML} --primus-path ${PRIMUS_DIR} \
    --attention-backend flash --no-gradient-accumulation-fusion ${HF_REF_ARGS} \
    --out ${OUT}/logits_primus.json --save-token-logprobs ${OUT}/token_logprobs.pt \
  && HIP_VISIBLE_DEVICES=1 torchrun --nproc-per-node 1 --master-port 29511 ${Q}/check_logits_vs_hf.py ${MODEL_ARGS} \
    --hf-checkpoint ${HF} --load ${TD} --attention-backend flash ${HF_REF_ARGS} --out ${OUT}/logits_plain.json"

run export "rm -rf ${RT}; python3 tools/convert_torch_dist_to_hf.py --input-dir ${TD}/release --output-dir ${RT} \
    --origin-hf-dir ${HF} --vocab-size ${VOCAB} -f"

run compare "python3 ${Q}/compare_hf_checkpoints.py ${HF} ${RT} --out ${OUT}/roundtrip.json"

GPUS=$(seq -s, $((8 - SERVE_TP)) 7)
run serve "python3 ${Q}/assemble_serve_dir.py --export ${RT} --origin ${HF} --out ${RT}_serve || exit 1
  export PYTHONPATH=${SGLANG_DIR}:\${PYTHONPATH} SGLANG_USE_AITER=1 HIP_VISIBLE_DEVICES=${GPUS}
  python3 -m sglang.launch_server --model-path ${RT}_serve --tp ${SERVE_TP} --context-length 131072 \
    --mem-fraction-static 0.8 ${SERVE_ARGS} --port 30111 --host 127.0.0.1 --trust-remote-code \
    > ${OUT}/sglang_server.log 2>&1 & SPID=\$!
  for i in \$(seq 1 180); do curl -sf http://127.0.0.1:30111/health >/dev/null && break; kill -0 \$SPID || exit 1; sleep 10; done
  grep -E 'max_total_num_tokens|mamba|KV Cache|max_running' ${OUT}/sglang_server.log | tail -8
  python3 ${Q}/check_sglang_serve.py --url http://127.0.0.1:30111 --token-logprobs ${TOKEN_LOGPROBS} \
    --out ${OUT}/serve.json; rc=\$?; kill \$SPID; exit \$rc"

echo "== $(date -u +%FT%TZ) done"; cat "${OUT}/status.txt"
