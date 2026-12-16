#!/bin/bash
# 1-node end-to-end SWE RL smoke on Qwen3.5-35B-A3B, run inside the container: Miles trainer + SGLang + session server,
# rollouts by the NeMo Gym swe_agents server (OpenHands on R2E-Gym, Apptainer on the host, see start_gym.sh).
#   4 trainer GPUs: Primus/Megatron EP4 x CP4 (zigzag), dynamic batching, R3.  4 rollout GPUs: one SGLang engine TP4.
# env: SWE_PROMPT_DATA (Miles-format JSONL from prepare_r2e_data.py), NEMO_GYM_URL, NUM_ROLLOUT, ROLLOUT_BATCH_SIZE,
#      N_SAMPLES, ASYNC (1 = train_async.py --fully-async)
set -euo pipefail
source /shared_inference/yuankach/mlperf-rl/scripts/env.sh
SWE_DIR=${MILES_DIR}/examples/primus/mlperf_rl_mi300/swe
L=${LOCAL_ROOT}/models
HF_CKPT=${HF_CKPT:-${L}/Qwen3.5-35B-A3B}
REF_CKPT=${REF_CKPT:-${L}/Qwen3.5-35B-A3B_torch_dist}
CP_SIZE=${CP_SIZE:-4}
CTX=${CTX:-65536}
# 16384 (CTX / CP) runs GPU memory out on 4 trainer GPUs once packed SWE trajectories fill it (fp32 logits alone are
# ~16 GB at a 248k vocab).
MAX_TOKENS_PER_GPU=${MAX_TOKENS_PER_GPU:-8192}
ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-2}
N_SAMPLES=${N_SAMPLES:-4}
cd ${MILES_DIR}
read -r -a MODEL_ARGS <<<"$(python3 -c "from miles.utils.external_utils.model_args_utils import load_model_args; print(load_model_args('qwen3.5-35B-A3B'))")"

export PYTHONUNBUFFERED=1 CUDA_DEVICE_MAX_CONNECTIONS=1 HSA_NO_SCRATCH_RECLAIM=1
export RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES=1 RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1
export MASTER_ADDR=127.0.0.1 no_proxy=127.0.0.1,localhost SGLANG_USE_AITER=1 HIP_FORCE_DEV_KERNARG=1
export SGLANG_DISABLE_MULTIMEM_AG=1 FLA_AUTOTUNE_IGNORE_NB=1
export NEMO_GYM_URL=${NEMO_GYM_URL:-http://127.0.0.1:12000}
export PYTHONPATH=${SWE_DIR}:${PYTHONPATH}
pkill -9 -f sglang.launch_server || true
ray stop --force >/dev/null 2>&1 || true
ray start --head --node-ip-address 127.0.0.1 --num-gpus 8 --disable-usage-stats >/dev/null

TRAIN_ENV_VARS=$(python3 -c 'import json,os; print(json.dumps({"PYTHONPATH": os.environ["TURBO_PYTHONPATH"] + ":" + os.environ["PYTHONPATH"]}))')
RUNTIME_ENV_JSON=$(python3 - <<'EOF'
import json, os
prefixes = ("SGLANG_", "NCCL_", "RAY_EXPERIMENTAL_", "PRIMUS_", "MILES_", "AITER_", "HSA_", "HIP_", "FLA_", "NEMO_GYM_", "SWE_")
keys = ["PYTHONPATH", "LD_LIBRARY_PATH", "PATH", "CUDA_DEVICE_MAX_CONNECTIONS", "MASTER_ADDR", "no_proxy",
        "PYTHONUNBUFFERED", "TRITON_CACHE_DIR", "HF_HOME"]
print(json.dumps({"env_vars": {k: v for k, v in os.environ.items() if k in keys or k.startswith(prefixes)}}))
EOF
)

ENTRY_ARGS=(train_async.py --fully-async)
[ "${ASYNC:-1}" = 1 ] || ENTRY_ARGS=(train.py)

ray job submit --address=http://127.0.0.1:8265 --runtime-env-json="${RUNTIME_ENV_JSON}" -- \
  python3 "${ENTRY_ARGS[@]}" \
  "${MODEL_ARGS[@]}" \
  --primus-config ${MILES_DIR}/examples/primus/qwen3.5-35B-A3B-bf16-rl.yaml --primus-path ${PRIMUS_DIR} \
  --train-backend megatron \
  --hf-checkpoint ${HF_CKPT} --ref-load ${REF_CKPT} --megatron-to-hf-mode raw \
  --prompt-data ${SWE_PROMPT_DATA} --input-key prompt --metadata-key metadata \
  --apply-chat-template-kwargs '{"enable_thinking": false}' \
  --rollout-shuffle \
  --custom-generate-function-path miles.rollout.generate_hub.agentic_tool_call.generate \
  --custom-agent-function-path swe_agent_function.run \
  --custom-rm-path swe_agent_function.reward_func \
  --dynamic-sampling-filter-path miles.rollout.filter_hub.dynamic_sampling_filters.check_no_aborted \
  --use-session-server --session-server-ip 0.0.0.0 --session-server-port ${SESSION_PORT:-30100} \
  --session-server-workers 16 --tito-model qwen35 \
  --num-rollout ${NUM_ROLLOUT:-2} --rollout-batch-size ${ROLLOUT_BATCH_SIZE} --n-samples-per-prompt ${N_SAMPLES} \
  --global-batch-size $(( ROLLOUT_BATCH_SIZE * N_SAMPLES )) \
  --rollout-max-response-len 8192 --max-seq-len ${CTX} \
  --rollout-temperature 1.0 \
  --advantage-estimator grpo --kl-coef 0.00 --entropy-coef 0.00 --eps-clip 0.2 --eps-clip-high 0.28 \
  --use-tis --use-rollout-routing-replay \
  --optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0.0 \
  --adam-beta1 0.9 --adam-beta2 0.999 --clip-grad 0.125 \
  --use-precision-aware-optimizer --no-save-optim --no-load-optim \
  --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 \
  --context-parallel-size ${CP_SIZE} --qkv-format thd \
  --use-dynamic-batch-size --max-tokens-per-gpu ${MAX_TOKENS_PER_GPU} \
  --primus-override seq_length=${CTX} \
  --expert-model-parallel-size 4 --expert-tensor-parallel-size 1 \
  --linear-attention-backend fla \
  --recompute-granularity full --recompute-method uniform --recompute-num-layers 1 \
  --micro-batch-size 1 --no-gradient-accumulation-fusion \
  --attention-dropout 0.0 --hidden-dropout 0.0 \
  --accumulate-allreduce-grads-in-fp32 --attention-softmax-in-fp32 --calculate-per-token-loss \
  --rollout-num-gpus-per-engine 4 \
  --sglang-mem-fraction-static 0.7 --sglang-kv-cache-dtype bfloat16 --sglang-context-length ${CTX} \
  --sglang-tool-call-parser qwen3_coder --sglang-reasoning-parser qwen3 \
  --sglang-disable-custom-all-reduce --sglang-cuda-graph-max-bs-decode 64 --mtp-num-layers 0 \
  --actor-num-nodes 1 --actor-num-gpus-per-node 4 --num-gpus-per-node 8 --rollout-num-gpus 4 \
  --train-env-vars "${TRAIN_ENV_VARS}" \
  "$@"
