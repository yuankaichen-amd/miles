#!/bin/bash
# GRPO with Claude Code episodes for Qwen3.8-27B (dense, 48 GDN + 16 gated full-attention layers).
# Derived from run-glm5.3-flash-bf16-hip-cc-rl.sh; same agent, grader, reward, async loop and optimizer.
# What differs from GLM-5.3:
#   model     Miles' Qwen3.5 spec on Megatron through --primus-config qwen3.8-27B-bf16-rl.yaml; --ref-load is
#             the torch_dist from tools/convert_hf_to_torch_dist.py (REF_LOAD), raw weight export to SGLang
#   chat      --tito-model qwen38small, qwen3 reasoning parser, qwen3_coder tool parser
#   dense     no routing replay, no expert parallelism
#   CP        zigzag (no --allgather-cp): the full-attention layers are TE ring attention; the GDN layers
#             relayout to fla's contiguous CP shards themselves
#   rollout   ROLLOUT_TP-GPU engines (default 2, four per node), triton attention, text-only (no vision tower)
set -euo pipefail

MILES_DIR=${MILES_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}
MEGATRON_DIR=${MEGATRON_DIR:-/root/Megatron-LM}
PRIMUS_DIR=${PRIMUS_DIR:-$(dirname "${MILES_DIR}")/Primus}
SGLANG_DIR=${SGLANG_DIR:-/sgl-workspace/sglang/python}
HF_CKPT=${HF_CKPT:?Set HF_CKPT to the Qwen3.8-27B HF checkpoint}
REF_LOAD=${REF_LOAD:?Set REF_LOAD to the Qwen3.8-27B torch_dist checkpoint}
PRIMUS_CONFIG=${PRIMUS_CONFIG:-${MILES_DIR}/examples/primus/qwen3.8-27B-bf16-rl.yaml}
HIP_TRAIN=${HIP_TRAIN:?Set HIP_TRAIN to the RFT jsonl}
HIP_VAL=${HIP_VAL:?Set HIP_VAL to a small eval jsonl}
: "${CC_NODES_FILE:?Set CC_NODES_FILE (written by cc_node.sh)}"
: "${HIP_SF_URL_FILE:?}" "${HIP_SANDBOX_TOKEN_FILE:?}"

TRAIN_NODES=${TRAIN_NODES:-4}
ROLLOUT_NODES=${ROLLOUT_NODES:-4}
ROLLOUT_TP=${ROLLOUT_TP:-2}
RESPONSE_LEN=${ROLLOUT_MAX_RESPONSE_LEN:-8192}
PROMPT_LEN=${ROLLOUT_MAX_PROMPT_LEN:-4096}
SGLANG_CONTEXT_LEN=${CC_CONTEXT:-$(( RESPONSE_LEN + PROMPT_LEN ))}

export PYTHONPATH="${MILES_DIR}:${MEGATRON_DIR}:${PRIMUS_DIR}:${SGLANG_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export PRIMUS_PATH="${PRIMUS_DIR}"
export PRIMUS_WORKSPACE=${PRIMUS_WORKSPACE:-/tmp/primus}
export QWEN38_TOKENIZER="${HF_CKPT}"
export PYTHONUNBUFFERED=1
export CUDA_DEVICE_MAX_CONNECTIONS=1
export RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES=1
export RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1
export CC_CONTEXT=${SGLANG_CONTEXT_LEN}
export SGLANG_USE_AITER=1

read -r -a MODEL_ARGS <<<"$(PYTHONPATH="${MILES_DIR}/scripts/models:${MILES_DIR}/miles/utils/external_utils" \
  python3 -c 'import importlib; print(importlib.import_module("qwen3.8-27B").model_args())')"

# 64 layers. The first stage also holds the embedding, the last the 248K-vocab LM head and its fp32 logits,
# so the last stage gets fewer layers.
case "${TRAIN_NODES}" in
  2) PP_ARGS=(--pipeline-model-parallel-size 2 --decoder-first-pipeline-num-layers 33) ;;
  4) PP_ARGS=(--pipeline-model-parallel-size 4 --decoder-first-pipeline-num-layers 16 --decoder-last-pipeline-num-layers 14) ;;
  8) PP_ARGS=(--pipeline-model-parallel-size 8 --decoder-first-pipeline-num-layers 9 --decoder-last-pipeline-num-layers 7) ;;
  *) echo "Qwen3.8 HIP RL expects TRAIN_NODES=2, 4 or 8" >&2; exit 1 ;;
esac

cd "${MILES_DIR}"

DATA_ORDER_ARGS=()
[ "${ROLLOUT_SHUFFLE:-1}" = 1 ] && DATA_ORDER_ARGS+=(--rollout-shuffle)
[ "${SKIP_EVAL_BEFORE_TRAIN:-1}" = 1 ] && DATA_ORDER_ARGS+=(--skip-eval-before-train)
EVAL_ARGS=(--eval-input-key prompt --eval-label-key label --eval-temperature "${EVAL_TEMPERATURE:-1.0}"
  --eval-max-response-len "${RESPONSE_LEN}" --custom-eval-rollout-log-function-path hip_cc_agent.log_eval_metrics)
if [ -n "${EVAL_CONFIG:-}" ]; then
  EVAL_ARGS+=(--eval-config "${EVAL_CONFIG}")
else
  EVAL_ARGS+=(--eval-prompt-data t2h-eval128 "${HIP_VAL}" --n-samples-per-eval-prompt "${N_SAMPLES_PER_EVAL_PROMPT:-1}")
fi
FILTER_ARGS=()
[ -n "${DYNAMIC_FILTER:-}" ] && FILTER_ARGS+=(--dynamic-sampling-filter-path "${DYNAMIC_FILTER}")
[ -n "${HIP_DATA_SOURCE:-}" ] && FILTER_ARGS+=(--data-source-path "${HIP_DATA_SOURCE}")
RADIX_ARGS=()
[ "${SGLANG_RADIX_CACHE:-0}" = 1 ] || RADIX_ARGS+=(--sglang-disable-radix-cache)

CP_SIZE=${CP_SIZE:-1}
MAX_TOKENS_PER_GPU=${MAX_TOKENS_PER_GPU:-16384}
if [ "${CP_SIZE}" -gt 1 ]; then
  PACKED_LEN=$(( MAX_TOKENS_PER_GPU * CP_SIZE ))
  [ "${PACKED_LEN}" -ge "${SGLANG_CONTEXT_LEN}" ] || { echo "MAX_TOKENS_PER_GPU*CP_SIZE < ${SGLANG_CONTEXT_LEN}" >&2; exit 1; }
else
  PACKED_LEN=${MAX_TOKENS_PER_GPU}
fi
SEQ_ARGS=(--context-parallel-size "${CP_SIZE}" --qkv-format thd --use-dynamic-batch-size --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU}"
  --primus-override seq_length=${PACKED_LEN})

CUDA_GRAPH_ARGS=()
[ "${SGLANG_CUDA_GRAPH:-1}" = 1 ] || CUDA_GRAPH_ARGS=(--sglang-disable-cuda-graph)
LM_ONLY_ARGS=()
# Off by default: SGLang's --language-model-only rejects Qwen3_5ForConditionalGeneration.
[ "${SGLANG_LANGUAGE_MODEL_ONLY:-0}" = 1 ] && LM_ONLY_ARGS=(--sglang-language-model-only)

export HSA_NO_SCRATCH_RECLAIM=1

TRAIN_ENV_VARS=$(python3 - <<'EOF'
import json, os
env = {}
if os.environ.get("TRAIN_PYTORCH_ALLOC_CONF"):
    env["PYTORCH_ALLOC_CONF"] = os.environ["TRAIN_PYTORCH_ALLOC_CONF"]
if os.environ.get("TRAIN_HSA_NO_SCRATCH_RECLAIM"):
    env["HSA_NO_SCRATCH_RECLAIM"] = os.environ["TRAIN_HSA_NO_SCRATCH_RECLAIM"]
if os.environ.get("TURBO_PYTHONPATH"):
    env["PYTHONPATH"] = os.environ["TURBO_PYTHONPATH"] + ":" + os.environ["PYTHONPATH"]
env.update({k: v for k, v in os.environ.items() if k.startswith(("TORCH_DISTRIBUTED_", "TORCH_NCCL_"))})
print(json.dumps(env))
EOF
)

RUNTIME_ENV_JSON=$(python3 - <<'EOF'
import json, os
prefixes = ("SGLANG_", "NCCL_", "GLOO_", "TP_SOCKET_", "RAY_EXPERIMENTAL_", "PRIMUS_", "MILES_", "HIP_", "AITER_", "CC_")
keys = ["PYTHONPATH", "LD_LIBRARY_PATH", "PATH", "QWEN38_TOKENIZER", "CUDA_DEVICE_MAX_CONNECTIONS", "HSA_NO_SCRATCH_RECLAIM",
        "MASTER_ADDR", "no_proxy", "PYTHONUNBUFFERED", "TRITON_CACHE_DIR"]
env = {k: v for k, v in os.environ.items() if k in keys or k.startswith(prefixes)}
print(json.dumps({"env_vars": env}))
EOF
)

ray job submit --address="http://127.0.0.1:8265" \
  --runtime-env-json="${RUNTIME_ENV_JSON}" \
  -- python3 "${MILES_DIR}/train_async.py" \
  --primus-config "${PRIMUS_CONFIG}" \
  --primus-path "${PRIMUS_DIR}" \
  --train-backend megatron \
  "${MODEL_ARGS[@]}" \
  --hf-checkpoint "${HF_CKPT}" \
  --ref-load "${REF_LOAD}" \
  --megatron-to-hf-mode raw \
  --prompt-data "${HIP_TRAIN}" \
  --input-key prompt \
  --label-key label \
  "${DATA_ORDER_ARGS[@]}" \
  --use-session-server v2 \
  --tito-model qwen38small \
  --custom-generate-function-path hip_cc_agent.generate \
  --custom-agent-function-path hip_cc_agent.run \
  --max-seq-len "${SGLANG_CONTEXT_LEN}" \
  --pause-generation-mode in_place \
  --sglang-reasoning-parser qwen3 \
  --sglang-tool-call-parser qwen3_coder \
  --custom-rollout-log-function-path hip_cc_agent.log_rollout_metrics \
  --num-rollout "${NUM_ROLLOUT:-100}" \
  --rollout-batch-size "${ROLLOUT_BATCH_SIZE:-8}" \
  --n-samples-per-prompt "${N_SAMPLES_PER_PROMPT:-8}" \
  --global-batch-size "$(( ${ROLLOUT_BATCH_SIZE:-8} * ${N_SAMPLES_PER_PROMPT:-8} ))" \
  --rollout-max-response-len "${RESPONSE_LEN}" \
  --rollout-max-prompt-len "${PROMPT_LEN}" \
  --rollout-max-context-len "${SGLANG_CONTEXT_LEN}" \
  --rollout-temperature 1.0 \
  --eval-interval "${EVAL_INTERVAL:-100000}" \
  "${EVAL_ARGS[@]}" \
  "${FILTER_ARGS[@]}" \
  --fully-async \
  --async-max-concurrent-samples "${ASYNC_MAX_CONCURRENT_SAMPLES:-128}" \
  --rollout-submission-granularity group \
  --advantage-estimator grpo \
  --kl-coef 0.00 \
  --entropy-coef 0.00 \
  --eps-clip 0.2 \
  --eps-clip-high 0.28 \
  --use-tis \
  --optimizer adam \
  --lr "${LR:-1e-6}" \
  --lr-decay-style constant \
  --weight-decay 0.1 \
  --adam-beta1 0.9 \
  --adam-beta2 0.98 \
  --optimizer-cpu-offload \
  --overlap-cpu-optimizer-d2h-h2d \
  --use-precision-aware-optimizer \
  --no-save-optim \
  --tensor-model-parallel-size 1 \
  "${PP_ARGS[@]}" \
  "${SEQ_ARGS[@]}" \
  --expert-model-parallel-size 1 \
  --expert-tensor-parallel-size 1 \
  --recompute-granularity full \
  --recompute-method uniform \
  --recompute-num-layers 1 \
  --micro-batch-size 1 \
  --no-gradient-accumulation-fusion \
  --attention-backend flash \
  --attention-dropout 0.0 \
  --hidden-dropout 0.0 \
  --accumulate-allreduce-grads-in-fp32 \
  --attention-softmax-in-fp32 \
  --calculate-per-token-loss \
  --rollout-num-gpus-per-engine "${ROLLOUT_TP}" \
  --sglang-mem-fraction-static "${SGLANG_MEM_FRACTION:-0.8}" \
  --sglang-attention-backend triton \
  "${CUDA_GRAPH_ARGS[@]}" \
  "${LM_ONLY_ARGS[@]}" \
  "${RADIX_ARGS[@]}" \
  --sglang-max-running-requests "${SGLANG_MAX_RUNNING_REQUESTS:-64}" \
  --sglang-chunked-prefill-size 16384 \
  --sglang-context-length "${SGLANG_CONTEXT_LEN}" \
  --actor-num-nodes "${TRAIN_NODES}" \
  --actor-num-gpus-per-node 8 \
  --num-gpus-per-node 8 \
  --rollout-num-gpus "$(( ROLLOUT_NODES * 8 ))" \
  --train-env-vars "${TRAIN_ENV_VARS}" \
  "$@"
