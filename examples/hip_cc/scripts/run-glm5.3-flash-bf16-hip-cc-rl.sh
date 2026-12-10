#!/bin/bash
# GRPO with Claude Code HIP episodes (plan §3, S1/S2/main run). Derived from
# examples/primus/run-glm5.3-flash-bf16-hip-rl.sh: session server v2, hip_cc_agent as the
# agent (cc-runner containers on the Miles nodes, final grades from the Crusoe HIP pool),
# one reward per episode, no sandbox nodes and no custom reward model.
set -euo pipefail

MILES_DIR=${MILES_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
MEGATRON_DIR=${MEGATRON_DIR:-/root/Megatron-LM}
PRIMUS_DIR=${PRIMUS_DIR:-$(dirname "${MILES_DIR}")/Primus}
SGLANG_DIR=${SGLANG_DIR:-/sgl-workspace/sglang/python}
DATA_DIR=${DATA_DIR:-/root/datasets}
HF_CKPT=${HF_CKPT:-/root/models/GLM-5.3-Flash-bf16}
PRIMUS_CONFIG=${PRIMUS_CONFIG:-${MILES_DIR}/examples/primus/glm5.3-flash-bf16-rl.yaml}
HIP_TRAIN=${HIP_TRAIN:?Set HIP_TRAIN to the RFT jsonl}
HIP_VAL=${HIP_VAL:?Set HIP_VAL to a small eval jsonl}
: "${CC_NODES_FILE:?Set CC_NODES_FILE (written by cc_node.sh)}"
: "${HIP_SF_URL_FILE:?}" "${HIP_SANDBOX_TOKEN_FILE:?}"

TRAIN_NODES=${TRAIN_NODES:-4}
ROLLOUT_NODES=${ROLLOUT_NODES:-4}
RESPONSE_LEN=${ROLLOUT_MAX_RESPONSE_LEN:-8192}
PROMPT_LEN=${ROLLOUT_MAX_PROMPT_LEN:-4096}
SGLANG_CONTEXT_LEN=${CC_CONTEXT:-$(( RESPONSE_LEN + PROMPT_LEN ))}

export PYTHONPATH="${MILES_DIR}:${MEGATRON_DIR}:${PRIMUS_DIR}:${SGLANG_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export PRIMUS_PATH="${PRIMUS_DIR}"
export PRIMUS_WORKSPACE=${PRIMUS_WORKSPACE:-/tmp/primus}
export GLM5_TOKENIZER="${HF_CKPT}"
export PYTHONUNBUFFERED=1
export CUDA_DEVICE_MAX_CONNECTIONS=1
export RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES=1
export RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1
export CC_CONTEXT=${SGLANG_CONTEXT_LEN}

export SGLANG_USE_AITER=1
# rocm: MI300 branch (SGLANG_DIR) with TileLang DSA, AITER MoE and decode CUDA graphs.
# legacy: image SGLang plus the torch KPool fallbacks, CUDA graphs off.
SGLANG_PROFILE=${SGLANG_PROFILE:-legacy}
if [ "${SGLANG_PROFILE}" = rocm ]; then
  export AITER_ONLINE_TUNE=0 HIP_FORCE_DEV_KERNARG=1
  SGLANG_PROFILE_ARGS=(--sglang-dsa-prefill-backend tilelang --sglang-dsa-decode-backend tilelang
    --sglang-moe-runner-backend aiter --sglang-cuda-graph-max-bs-decode 128)
else
  export SGLANG_OPT_DEEPGEMM_HC_PRENORM=0
  export SGLANG_OPT_USE_TILELANG_MHC_PRE=0
  export SGLANG_OPT_USE_TILELANG_MHC_POST=0
  export SGLANG_OPT_FUSE_MHC_POST_PRE=0
  export SGLANG_DSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD=0
  SGLANG_PROFILE_ARGS=()
fi

case "${TRAIN_NODES}" in
  4) PP_ARGS=(--pipeline-model-parallel-size 4 --decoder-first-pipeline-num-layers 12 --decoder-last-pipeline-num-layers 11) ;;
  # 5 + 6x6 + 4 layers; the last stage also holds the LM head.
  # 8 nodes: one PP stage per node. 16 nodes: the same 8 stages with data parallel 2.
  8|16) PP_ARGS=(--pipeline-model-parallel-size 8 --decoder-first-pipeline-num-layers 5 --decoder-last-pipeline-num-layers 4) ;;
  # 12 nodes: PP=12 x CP=8 = 96 GPUs at data parallel 1 (PP=8 x CP=8 does not divide 96); 3 + 4x10 + 2 layers.
  12) PP_ARGS=(--pipeline-model-parallel-size 12 --decoder-first-pipeline-num-layers 3 --decoder-last-pipeline-num-layers 2) ;;
  *) echo "HIP RL expects TRAIN_NODES=4, 8, 12 or 16" >&2; exit 1 ;;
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

# CP_SIZE>1 packs THD and splits each sequence contiguously across the CP ranks
# (needs the Primus THD/CP attention changes). CP and EP fold onto the same GPUs.
CP_SIZE=${CP_SIZE:-1}
if [ "${CP_SIZE}" -gt 1 ]; then
  MAX_TOKENS_PER_GPU=${MAX_TOKENS_PER_GPU:-4096}
  PACKED_LEN=$(( MAX_TOKENS_PER_GPU * CP_SIZE ))
  [ "${PACKED_LEN}" -ge "${SGLANG_CONTEXT_LEN}" ] || { echo "MAX_TOKENS_PER_GPU*CP_SIZE < ${SGLANG_CONTEXT_LEN}" >&2; exit 1; }
  export K3P_KDA_CONV=${K3P_KDA_CONV:-fla} PRIMUS_DSA_BWD_BLOCK_H=${PRIMUS_DSA_BWD_BLOCK_H:-32}
  SEQ_ARGS=(--context-parallel-size "${CP_SIZE}" --qkv-format thd --allgather-cp
    --use-dynamic-batch-size --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU}"
    --primus-override seq_length=${PACKED_LEN} max_position_embeddings=${PACKED_LEN})
else
  SEQ_ARGS=(--context-parallel-size 1 --qkv-format bshd)
fi

CUDA_GRAPH_ARGS=(--sglang-disable-cuda-graph)
[ "${SGLANG_CUDA_GRAPH:-0}" = 1 ] || [ "${SGLANG_PROFILE}" = rocm ] && CUDA_GRAPH_ARGS=()

export HSA_NO_SCRATCH_RECLAIM=1

TRAIN_ENV_VARS=$(python3 - <<'EOF'
import json, os
env = {}
if os.environ.get("TRAIN_PYTORCH_ALLOC_CONF"):
    env["PYTORCH_ALLOC_CONF"] = os.environ["TRAIN_PYTORCH_ALLOC_CONF"]
# The rollout engines keep HSA_NO_SCRATCH_RECLAIM=1; trainers can override it (0 = let ROCr reclaim scratch).
if os.environ.get("TRAIN_HSA_NO_SCRATCH_RECLAIM"):
    env["HSA_NO_SCRATCH_RECLAIM"] = os.environ["TRAIN_HSA_NO_SCRATCH_RECLAIM"]
if os.environ.get("TURBO_PYTHONPATH"):
    env["PYTHONPATH"] = os.environ["TURBO_PYTHONPATH"] + ":" + os.environ["PYTHONPATH"]
for key in ("K3P_KDA_CONV", "PRIMUS_DSA_DKV_SAFE", "PRIMUS_DSA_BWD_BLOCK_H", "PRIMUS_DSA_BWD_NUM_STAGES", "PRIMUS_DSA_BWD_R_CHUNK"):
    if os.environ.get(key):
        env[key] = os.environ[key]
env.update({k: v for k, v in os.environ.items() if k.startswith(("TORCH_DISTRIBUTED_", "TORCH_NCCL_"))})
print(json.dumps(env))
EOF
)

RUNTIME_ENV_JSON=$(python3 - <<'EOF'
import json, os
prefixes = ("SGLANG_", "NCCL_", "GLOO_", "TP_SOCKET_", "RAY_EXPERIMENTAL_", "PRIMUS_", "MILES_", "HIP_", "AITER_", "K3P_", "CC_", "POOL_")
keys = ["PYTHONPATH", "LD_LIBRARY_PATH", "PATH", "GLM5_TOKENIZER", "CUDA_DEVICE_MAX_CONNECTIONS", "HSA_NO_SCRATCH_RECLAIM",
        "HIP_FORCE_DEV_KERNARG",
        "MASTER_ADDR", "no_proxy", "PYTHONUNBUFFERED", "TRITON_CACHE_DIR"]
env = {k: v for k, v in os.environ.items() if k in keys or k.startswith(prefixes)}
print(json.dumps({"env_vars": env}))
EOF
)

RAY_ADDR="http://127.0.0.1:8265"
SUBMISSION_ID="miles_$(date +%s)_$$"
job_status() { ray job status --address="${RAY_ADDR}" "${SUBMISSION_ID}" 2>/dev/null | grep -oE "': [A-Z]+" | tail -1 | tr -dc 'A-Z' || true; }

submit_rc=0
ray job submit --address="${RAY_ADDR}" \
  --submission-id "${SUBMISSION_ID}" \
  --runtime-env-json="${RUNTIME_ENV_JSON}" \
  -- python3 "${MILES_ENTRY:-${MILES_DIR}/train_async.py}" \
  --primus-config "${PRIMUS_CONFIG}" \
  --primus-path "${PRIMUS_DIR}" \
  --train-backend megatron \
  --hf-checkpoint "${HF_CKPT}" \
  --ref-load "${HF_CKPT}" \
  --megatron-to-hf-mode raw \
  --prompt-data "${HIP_TRAIN}" \
  --input-key prompt \
  --label-key label \
  "${DATA_ORDER_ARGS[@]}" \
  --use-session-server v2 \
  --tito-model glm53 \
  --custom-generate-function-path hip_cc_agent.generate \
  --custom-agent-function-path hip_cc_agent.run \
  --max-seq-len "${SGLANG_CONTEXT_LEN}" \
  --pause-generation-mode in_place \
  --sglang-reasoning-parser glm45 \
  --sglang-tool-call-parser glm47 \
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
  --use-rollout-routing-replay \
  --kl-coef 0.00 \
  --entropy-coef 0.00 \
  --eps-clip 0.2 \
  --eps-clip-high 0.28 \
  --use-tis \
  --optimizer adam \
  --lr 3e-6 \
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
  --expert-model-parallel-size 8 \
  --expert-tensor-parallel-size 1 \
  --recompute-granularity full \
  --recompute-method uniform \
  --recompute-num-layers 1 \
  --micro-batch-size 1 \
  --no-gradient-accumulation-fusion \
  --attention-dropout 0.0 \
  --hidden-dropout 0.0 \
  --accumulate-allreduce-grads-in-fp32 \
  --attention-softmax-in-fp32 \
  --calculate-per-token-loss \
  --rollout-num-gpus-per-engine 8 \
  --sglang-mem-fraction-static "${SGLANG_MEM_FRACTION:-0.8}" \
  "${CUDA_GRAPH_ARGS[@]}" \
  "${SGLANG_PROFILE_ARGS[@]}" \
  "${RADIX_ARGS[@]}" \
  --sglang-max-running-requests "${SGLANG_MAX_RUNNING_REQUESTS:-128}" \
  --sglang-chunked-prefill-size 16384 \
  --sglang-context-length "${SGLANG_CONTEXT_LEN}" \
  --actor-num-nodes "${TRAIN_NODES}" \
  --actor-num-gpus-per-node 8 \
  --num-gpus-per-node 8 \
  --rollout-num-gpus "$(( ROLLOUT_NODES * 8 ))" \
  --train-env-vars "${TRAIN_ENV_VARS}" \
  "$@" || submit_rc=$?

# The submit client's log stream can close while the job keeps running, so the job's own status decides when
# training is over. Re-following with `ray job logs` would replay the whole log and double-count the
# 'perf/step_time' lines save_predictive reads, so tail the driver log from its current end instead.
status=$(job_status)
if [ "${status}" = RUNNING ] || [ "${status}" = PENDING ]; then
  echo "$(date -u) ray job ${SUBMISSION_ID} still ${status} after its log stream closed; waiting on its status"
  tail -n 0 -F "/tmp/ray/session_latest/logs/job-driver-${SUBMISSION_ID}.log" 2>/dev/null &
  tail_pid=$!
  while [ "${status}" = RUNNING ] || [ "${status}" = PENDING ]; do
    sleep 30
    status=$(job_status)
  done
  kill "${tail_pid}" 2>/dev/null || true
  echo "$(date -u) ray job ${SUBMISSION_ID} ended: ${status:-unknown}"
  [ "${status}" = SUCCEEDED ] && exit 0
  exit 1
fi
exit "${submit_rc}"
