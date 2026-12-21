#!/bin/bash
# 1-node feature smoke on Qwen3.5-35B-A3B (same GDN + MoE family as the 397B), run inside the container.
#   4 trainer GPUs: Primus/Megatron TP1 PP1 CP2 EP4 (DP2), THD zigzag CP (ALLGATHER_CP=1 for --allgather-cp) + dynamic batching
#   4 rollout GPUs: one SGLang engine TP4, BF16, behind the Infera router (ROUTER=infera, the default)
#   fully async, rollout routing replay (R3), BF16 trainer and rollout.
# usage: run_smoke_35b.sh convert|train
set -euo pipefail
source /shared_nfs/yuankach/mlperf-rl/scripts/env.sh
L=${LOCAL_ROOT}/models
HF_CKPT=${HF_CKPT:-${L}/Qwen3.5-35B-A3B}
REF_CKPT=${REF_CKPT:-${L}/Qwen3.5-35B-A3B_torch_dist}
DATA=${ROOT}/data
CP_SIZE=${CP_SIZE:-2}
MAX_TOKENS_PER_GPU=${MAX_TOKENS_PER_GPU:-8192}
RESPONSE_LEN=${RESPONSE_LEN:-8192}
PROMPT_LEN=${PROMPT_LEN:-1024}
CTX=$(( RESPONSE_LEN + PROMPT_LEN ))
cd ${MILES_DIR}
MODEL_TYPE=${MODEL_TYPE:-qwen3.5-35B-A3B}
read -r -a MODEL_ARGS <<<"$(python3 -c "from miles.utils.external_utils.model_args_utils import load_model_args; print(load_model_args('${MODEL_TYPE}'))")"
[ ${#MODEL_ARGS[@]} -gt 10 ] || { echo "empty model args for ${MODEL_TYPE}"; exit 1; }

if [ "$1" = convert ]; then
  [ -f ${REF_CKPT}/latest_checkpointed_iteration.txt ] && { echo "already converted"; exit 0; }
  torchrun --nproc-per-node 8 tools/convert_hf_to_torch_dist.py "${MODEL_ARGS[@]}" \
    --hf-checkpoint ${HF_CKPT} --save ${REF_CKPT} --expert-model-parallel-size 8
  exit 0
fi

export PYTHONUNBUFFERED=1 CUDA_DEVICE_MAX_CONNECTIONS=1 HSA_NO_SCRATCH_RECLAIM=1
export RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES=1 RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1
export MASTER_ADDR=127.0.0.1 no_proxy=127.0.0.1 SGLANG_USE_AITER=1 HIP_FORCE_DEV_KERNARG=1
export SGLANG_DISABLE_MULTIMEM_AG=${SGLANG_DISABLE_MULTIMEM_AG:-1}
ROUTER_ARGS=()
if [ "${ROUTER:-infera}" = infera ]; then
  export PYTHONPATH=${INFERA_DIR:-${WORK}/Infera}:${INFERA_DEPS:-${WORK}/infera-deps}:${PYTHONPATH}
  ROUTER_ARGS=(--router infera)
fi
pkill -9 -f sglang.launch_server || true
ray stop --force >/dev/null 2>&1 || true
ray start --head --node-ip-address 127.0.0.1 --num-gpus 8 --disable-usage-stats >/dev/null

TRAIN_ENV_VARS=$(python3 - <<'EOF2'
import json, os
env = {"PYTHONPATH": ":".join(p for p in (os.environ.get("TURBO_PYTHONPATH", ""), os.environ["PYTHONPATH"]) if p)}
env.update({k: v for k, v in os.environ.items() if k.startswith(("USE_ROCM_AITER_", "MILES_DBG_"))})
print(json.dumps(env))
EOF2
)
RUNTIME_ENV_JSON=$(python3 - <<'EOF'
import json, os
prefixes = ("SGLANG_", "NCCL_", "RAY_EXPERIMENTAL_", "PRIMUS_", "MILES_", "AITER_", "HSA_", "HIP_")
keys = ["PYTHONPATH", "LD_LIBRARY_PATH", "PATH", "CUDA_DEVICE_MAX_CONNECTIONS", "MASTER_ADDR", "no_proxy",
        "PYTHONUNBUFFERED", "TRITON_CACHE_DIR", "HF_HOME"]
print(json.dumps({"env_vars": {k: v for k, v in os.environ.items() if k in keys or k.startswith(prefixes)}}))
EOF
)

# ASYNC=0 runs the synchronous train.py (needed for --load-debug-rollout-data replays); R3=0 drops routing replay.
ENTRY_ARGS=(train_async.py --fully-async)
[ "${ASYNC:-1}" = 1 ] || ENTRY_ARGS=(train.py)
R3_ARGS=(--use-rollout-routing-replay)
# Zigzag CP by default: --allgather-cp hands each rank a contiguous shard (built for DSA attention), but Qwen3.5's
# full-attention layers use TE CP attention + THD RoPE, which assume the zigzag layout (trainer logprobs off by ~0.25 vs SGLang).
AG_ARGS=()
[ "${ALLGATHER_CP:-0}" = 1 ] && AG_ARGS=(--allgather-cp)
[ "${R3:-1}" = 1 ] || R3_ARGS=()

ray job submit --address=http://127.0.0.1:8265 --runtime-env-json="${RUNTIME_ENV_JSON}" -- \
  python3 "${ENTRY_ARGS[@]}" \
  "${MODEL_ARGS[@]}" \
  --primus-config ${MILES_DIR}/examples/primus/qwen3.5-35B-A3B-bf16-rl.yaml --primus-path ${PRIMUS_DIR} \
  --train-backend megatron \
  --hf-checkpoint ${HF_CKPT} --ref-load ${REF_CKPT} --megatron-to-hf-mode raw \
  --prompt-data ${DATA}/dapo-math-17k/dapo-math-17k.jsonl --input-key prompt --label-key label \
  --apply-chat-template --apply-chat-template-kwargs '{"enable_thinking": false}' \
  --rollout-shuffle --rm-type math "${ROUTER_ARGS[@]}" \
  --num-rollout ${NUM_ROLLOUT:-6} --rollout-batch-size ${ROLLOUT_BATCH_SIZE:-8} --n-samples-per-prompt 8 \
  --global-batch-size $(( ${ROLLOUT_BATCH_SIZE:-8} * 8 )) \
  --rollout-max-response-len ${RESPONSE_LEN} --rollout-max-prompt-len ${PROMPT_LEN} --max-seq-len ${CTX} \
  --rollout-temperature 1.0 \
  --advantage-estimator grpo --kl-coef 0.00 --entropy-coef 0.00 --eps-clip 0.2 --eps-clip-high 0.28 \
  --use-tis \
  "${R3_ARGS[@]}" \
  --optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0.0 \
  --adam-beta1 0.9 --adam-beta2 0.999 --clip-grad 0.125 \
  --use-precision-aware-optimizer --no-save-optim --no-load-optim \
  --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 \
  --context-parallel-size ${CP_SIZE} --qkv-format thd "${AG_ARGS[@]}" \
  --use-dynamic-batch-size --max-tokens-per-gpu ${MAX_TOKENS_PER_GPU} \
  --primus-override seq_length=$(( MAX_TOKENS_PER_GPU * CP_SIZE )) ${PRIMUS_EXTRA:-} \
  --expert-model-parallel-size 4 --expert-tensor-parallel-size 1 \
  --linear-attention-backend fla \
  --recompute-granularity full --recompute-method uniform --recompute-num-layers 1 \
  --micro-batch-size 1 --no-gradient-accumulation-fusion \
  --attention-dropout 0.0 --hidden-dropout 0.0 \
  --accumulate-allreduce-grads-in-fp32 --attention-softmax-in-fp32 --calculate-per-token-loss \
  --rollout-num-gpus-per-engine 4 \
  --sglang-mem-fraction-static 0.7 --sglang-kv-cache-dtype bfloat16 \
  --sglang-context-length ${CTX} \
  --actor-num-nodes 1 --actor-num-gpus-per-node 4 --num-gpus-per-node 8 --rollout-num-gpus 4 \
  --train-env-vars "${TRAIN_ENV_VARS}" \
  "${@:2}"
