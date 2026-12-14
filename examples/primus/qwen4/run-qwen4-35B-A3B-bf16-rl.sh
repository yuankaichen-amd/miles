#!/bin/bash
# GRPO on Qwen4-35B-A3B (BF16, text backbone) with the native Primus qwen4_moe model, inside the head container
# of a Ray cluster of 1 training + 1 inference MI355X node (Crusoe). Synchronous train.py: every rollout is sampled
# with the weights the trainer just synced. DAPO-Math with the dapo rule reward (smoke A); extra args are appended.
#   trainer  1 node: TP1 PP1 CP${CP} EP8 ETP1, DP = 8 / CP, GPU Adam, no recompute, packed THD + dynamic batching
#            (CP>1 uses the contiguous all-gather layout, the only one Qwen4's GDN, QSA and PLE support)
#   rollout  1 node: 4 SGLang TP2 engines
# Initial weights come from the HF checkpoint through Primus' online loader (--ref-load HF_CKPT, no torch_dist);
# KL is off, so there is no reference model. Weight sync is bf16, text backbone only (PLE n-gram table stays put).
#   HF_CKPT  staged checkpoint with the meta tokenizer files (crusoe_node.sh)
#   JIT_CACHE  Triton, TorchInductor and comgr caches; on /shared_nfs they cut the first step's compile time
#   CP, MAX_TOKENS_PER_GPU, RESPONSE_LEN, NUM_ROLLOUT, ROLLOUT_BATCH_SIZE, N_SAMPLES, OUT,
#   ROUTING_REPLAY (default 1 = R3; 0 routes on the trainer's own top-k), CHECK_ROUTING, ROUTER_DTYPE (bf16 | fp32),
#   DECODE_GRAPH (default 1 = SGLang decode CUDA graphs; 0 = eager decode), GRAPH_MAX_BS,
#   ROLLOUT_TP (default 1: eight engines), DUMP_DETAILS (default 1; 0 = metric events only),
#   RECOMPUTE (none | full | selective; default none), GPU_ADAM (default 1; 0 = CPU Adam with the state offloaded)
set -euo pipefail

MILES_DIR=${MILES_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}
MEGATRON_DIR=${MEGATRON_DIR:-/root/Megatron-LM}
PRIMUS_DIR=${PRIMUS_DIR:?}
SGLANG_DIR=${SGLANG_DIR:-/sgl-workspace/sglang/python}
HF_CKPT=${HF_CKPT:?}
OUT=${OUT:?}
PRIMUS_CONFIG=${PRIMUS_CONFIG:-${MILES_DIR}/examples/primus/qwen4-35B-A3B-bf16-rl.yaml}
DATA=${DATA:-/shared_nfs/yuankach/datasets/dapo-math-17k/dapo-math-17k.jsonl}

CP=${CP:-4}
MAX_TOKENS_PER_GPU=${MAX_TOKENS_PER_GPU:-8192}
PROMPT_BUDGET=${PROMPT_BUDGET:-2048}
RESPONSE_LEN=${RESPONSE_LEN:-$(( MAX_TOKENS_PER_GPU * CP - PROMPT_BUDGET ))}
NUM_ROLLOUT=${NUM_ROLLOUT:-5}
ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-8}
N_SAMPLES=${N_SAMPLES:-8}
ROLLOUT_TP=${ROLLOUT_TP:-1}
# A packed sequence (prompt + response) must fit in one CP group's token budget.
[ $(( MAX_TOKENS_PER_GPU * CP )) -ge $(( RESPONSE_LEN + PROMPT_BUDGET )) ] || {
  echo "MAX_TOKENS_PER_GPU x CP = $(( MAX_TOKENS_PER_GPU * CP )) < prompt + response $(( RESPONSE_LEN + PROMPT_BUDGET ))" >&2; exit 1; }
CP_ARGS=(--context-parallel-size "${CP}")
[ "${CP}" -gt 1 ] && CP_ARGS+=(--allgather-cp)
# R3: SGLang returns each token's routed experts and the trainer's routers replay them instead of their own top-k.
REPLAY_ARGS=()
[ "${ROUTING_REPLAY:-1}" = 1 ] && REPLAY_ARGS+=(--use-rollout-routing-replay)
# Per-layer rate at which the trainer's own top-k disagrees with the rollout's (routing/rollout_disagree_*).
[ "${CHECK_ROUTING:-0}" = 1 ] && REPLAY_ARGS+=(--check-rollout-routing)
# Decode CUDA graphs (DECODE_GRAPH=1) are captured up to the batch one engine can hold: the whole rollout batch.
if [ "${DECODE_GRAPH:-1}" = 1 ]; then
  GRAPH_ARGS=(--sglang-cuda-graph-max-bs-decode "${GRAPH_MAX_BS:-64}")
else
  GRAPH_ARGS=(--sglang-disable-decode-cuda-graph)
fi
# DUMP_DETAILS=0 keeps only the metric events: the per-step rollout and train tensors are about 1 GB per 64 samples.
if [ "${DUMP_DETAILS:-1}" = 1 ]; then
  DUMP_ARGS=(--dump-details "${OUT}/dump")
else
  DUMP_ARGS=(--save-debug-event-data "${OUT}/dump/events")
fi
# No recompute peaks at about 205 GB per GPU with GPU Adam at 8192 tokens per GPU; full recompute at about 143 GB.
# Selective recompute only covers core attention, which TE's fused attention already does not store: same as none.
case "${RECOMPUTE:-none}" in
  full) RECOMPUTE_ARGS=(--recompute-granularity full --recompute-method uniform --recompute-num-layers 1) ;;
  selective) RECOMPUTE_ARGS=(--recompute-granularity selective) ;;
  none) RECOMPUTE_ARGS=() ;;
  *) echo "RECOMPUTE must be full, selective or none, got ${RECOMPUTE}" >&2; exit 1 ;;
esac
# GPU_ADAM=1 keeps the fp32 Adam state (about 53 GB per GPU) on the GPU, where Primus' fused Adam runs.
if [ "${GPU_ADAM:-1}" = 1 ]; then
  OPTIM_ARGS=()
else
  OPTIM_ARGS=(--optimizer-cpu-offload --overlap-cpu-optimizer-d2h-h2d --use-precision-aware-optimizer)
fi
mkdir -p "${OUT}"

export PYTHONPATH="${MILES_DIR}:${MEGATRON_DIR}:${PRIMUS_DIR}:${SGLANG_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export PRIMUS_PATH="${PRIMUS_DIR}" PRIMUS_WORKSPACE=${OUT}/primus
export PYTHONUNBUFFERED=1 CUDA_DEVICE_MAX_CONNECTIONS=1 SGLANG_USE_AITER=1 HSA_NO_SCRATCH_RECLAIM=1
export RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES=1 RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1
export MILES_CLEAR_MEMORY_PER_PHASE=${MILES_CLEAR_MEMORY_PER_PHASE:-1} MILES_MEMORY_AFTER_FIRST_BACKWARD=1
export MILES_MEMORY_LOG_DIR=${OUT}/memory MILES_WEIGHT_UPDATE_BUCKET_TIMING=1 MILES_WEIGHT_UPDATE_BUCKET_TIMING_DIR=${OUT}/bucket-timing
# RDMA on Crusoe hangs in the weight-sync broadcast's connection setup; NCCL over TCP on ens3.
export NCCL_SOCKET_IFNAME=ens3 GLOO_SOCKET_IFNAME=ens3 TP_SOCKET_IFNAME=ens3 NCCL_IB_DISABLE=1 NCCL_DEBUG=${NCCL_DEBUG:-WARN}
export MASTER_ADDR=${MASTER_ADDR:?} no_proxy="${MASTER_ADDR},127.0.0.1,localhost"
JIT_CACHE=${JIT_CACHE:?}
export TRITON_CACHE_DIR=${JIT_CACHE}/triton TORCHINDUCTOR_CACHE_DIR=${JIT_CACHE}/torchinductor
export AMD_COMGR_CACHE=1 AMD_COMGR_CACHE_DIR=${JIT_CACHE}/comgr
mkdir -p "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}" "${AMD_COMGR_CACHE_DIR}"

# Primus-Turbo pins a FlyDSL release the rollout engines' aiter cannot use: only the trainers see it.
TRAIN_ENV_VARS=$(python3 -c 'import json, os; print(json.dumps({"PYTHONPATH": os.environ["TURBO_PYTHONPATH"] + ":" + os.environ["PYTHONPATH"]}))')
RUNTIME_ENV_JSON=$(python3 - <<'EOF'
import json, os
prefixes = ("SGLANG_", "NCCL_", "GLOO_", "TP_SOCKET_", "RAY_EXPERIMENTAL_", "PRIMUS_", "MILES_", "HSA_", "AMD_COMGR_")
keys = ["PYTHONPATH", "CUDA_DEVICE_MAX_CONNECTIONS", "MASTER_ADDR", "no_proxy", "PYTHONUNBUFFERED", "TRITON_CACHE_DIR",
        "TORCHINDUCTOR_CACHE_DIR"]
print(json.dumps({"env_vars": {k: v for k, v in os.environ.items() if k in keys or k.startswith(prefixes)}}))
EOF
)

# Qwen4 layers are not uniform (GDN or full attention, PLE on a few), so checkpoints keep each layer under its own
# key: Megatron's stacked layer axis would leave gaps that its save-time sharding validation rejects.
# Primus' pre_trainer.yaml sets finetune: true, which makes a --load resume restart at iteration 0. Miles sets finetune
# itself when there is no checkpoint to resume.
PRIMUS_OVERRIDES=(seq_length=$(( MAX_TOKENS_PER_GPU * CP )) ple_hf_checkpoint="${HF_CKPT}" hetereogenous_dist_checkpoint=true finetune=false)
# SGLang's gate is a bf16 linear: an unset router dtype gives the trainer the same bf16 logits (the yaml says fp32).
case "${ROUTER_DTYPE:-bf16}" in
  bf16) PRIMUS_OVERRIDES+=(moe_router_dtype=None) ;;
  fp32) ;;
  *) echo "ROUTER_DTYPE must be bf16 or fp32, got ${ROUTER_DTYPE}" >&2; exit 1 ;;
esac

cd "${MILES_DIR}"
ray job submit --address="http://127.0.0.1:8265" --runtime-env-json="${RUNTIME_ENV_JSON}" -- \
  python3 "${MILES_DIR}/train.py" \
  --primus-config "${PRIMUS_CONFIG}" \
  --primus-path "${PRIMUS_DIR}" \
  --primus-override "${PRIMUS_OVERRIDES[@]}" \
  --train-backend megatron \
  --hf-checkpoint "${HF_CKPT}" \
  --ref-load "${HF_CKPT}" \
  --megatron-to-hf-mode raw \
  --prompt-data "${DATA}" --input-key prompt --label-key label --apply-chat-template --rollout-shuffle \
  --rm-type dapo --reward-key score \
  --num-rollout "${NUM_ROLLOUT}" \
  --rollout-batch-size "${ROLLOUT_BATCH_SIZE}" \
  --n-samples-per-prompt "${N_SAMPLES}" \
  --global-batch-size $(( ROLLOUT_BATCH_SIZE * N_SAMPLES )) \
  --rollout-max-response-len "${RESPONSE_LEN}" \
  --rollout-temperature 1.0 \
  --advantage-estimator grpo --kl-coef 0.00 --entropy-coef 0.00 --eps-clip 0.2 --eps-clip-high 0.28 --use-tis \
  --optimizer adam --lr "${LR:-1e-6}" --lr-decay-style constant --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.98 \
  "${OPTIM_ARGS[@]}" \
  --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 \
  "${CP_ARGS[@]}" --qkv-format thd --use-dynamic-batch-size --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU}" \
  --expert-model-parallel-size 8 --expert-tensor-parallel-size 1 \
  "${RECOMPUTE_ARGS[@]}" \
  --micro-batch-size 1 --no-gradient-accumulation-fusion \
  --attention-dropout 0.0 --hidden-dropout 0.0 \
  --accumulate-allreduce-grads-in-fp32 --attention-softmax-in-fp32 --calculate-per-token-loss \
  --rollout-num-gpus 8 --rollout-num-gpus-per-engine "${ROLLOUT_TP}" \
  --sglang-mem-fraction-static 0.8 --sglang-attention-backend triton "${GRAPH_ARGS[@]}" --sglang-disable-prefill-cuda-graph \
  --sglang-context-length $(( RESPONSE_LEN + PROMPT_BUDGET + 1024 )) --sglang-router-policy round_robin \
  --actor-num-nodes 1 --actor-num-gpus-per-node 8 --num-gpus-per-node 8 \
  --train-env-vars "${TRAIN_ENV_VARS}" \
  "${DUMP_ARGS[@]}" \
  "${REPLAY_ARGS[@]}" \
  "$@"
