#!/bin/bash
# Qwen3.5-397B-A17B GRPO, 8 trainer + 8 SGLang nodes, run inside the Ray head container (see ray_cluster.sh).
#   Trainer: Primus/Megatron BF16, TP1 PP8 (6/8x6/6 layers) EP8, CP8 folded onto EP's GPUs (THD, zigzag CP),
#            dynamic batching, distributed Adam offloaded to CPU.
#   Rollout: 8 SGLang engines (TP8, BF16 weights + KV). Engines start from dummy weights; train_async.py pushes
#            the trainer weights before the first rollout. SGLANG_LOCAL_WEIGHTS=1 loads the real HF weights from
#            node-local NVMe instead (run16.sbatch stages them; ~8 min TP8 load vs ~1.7 h from NFS).
#   fully async, rollout routing replay (R3).
# DATA=dapo (default) is the pipeline check. DATA=swe is the MLPerf SWE task (64K context, 16 samples per prompt):
#   rollouts through the session server to NeMo Gym swe_agents (swe/swe_args.sh; Gym must be up at NEMO_GYM_URL).
# ROUTER=infera puts AMD Infera in front of the SGLang engines (--router infera) instead of sgl-router; Infera
#   (INFERA_DIR) and its pure-Python dependencies (INFERA_DEPS) go on PYTHONPATH.
# PD=1 (needs ROUTER=infera) splits the rollout nodes into prefill and decode engines, TP8 each:
#   PD_PREFILL_ENGINES (6) prefill, the rest decode. KV and linear-attention state move between them over RDMA on
#   the NCCL_IB_HCA NICs (PD_TRANSFER_BACKEND, default mooncake). PD_PAUSE_MODE (in_place) is how a weight sync
#   quiesces the engines while Infera holds new calls: in_place keeps the decode engines' calls and their KV and
#   decodes their remaining tokens on the new weights; drain lets every call in flight finish on the old weights
#   first. Neither aborts a call. PD_PREFILL_MEM_FRACTION (0.75) and PD_PREFILL_MAMBA_RATIO (0.3) size the prefill
#   engines' prefix cache. At 32 nodes the first weight sync ran prefill engines out of memory in RCCL at 0.88 and
#   0.85; 0.75 leaves the same headroom as the decode engines, which survived it.
# INFERA_ROUTERS (4 with PD=1, else 1) Infera router processes (--infera-num-routers). One router process tops out at
#   about 25 PD calls/s with R3 (12.5 before the raw-bytes R3 splice); 512 concurrent SWE episodes need about 83.
#   Session server i talks to router i mod INFERA_ROUTERS, so a session stays on one router.
set -euo pipefail
source ${SCRIPTS_DIR:-/shared_inference/yuankach/mlperf-rl/scripts}/env.sh
HF_CKPT=${HF_CKPT:-${MODELS}/Qwen/Qwen3.5-397B-A17B}
if [ "${SGLANG_LOCAL_WEIGHTS:-0}" = 1 ]; then
  HF_CKPT=${LOCAL_HF_CKPT:-/mnt/m2m_nobackup/yuankach-mlperf/models/Qwen3.5-397B-A17B}
  export MILES_SGLANG_DUMMY_LOAD=0
fi
REF_CKPT=${REF_CKPT:-${ROOT}/models/Qwen3.5-397B-A17B_torch_dist}
TRAIN_NODES=${TRAIN_NODES:-8}
ROLLOUT_NODES=${ROLLOUT_NODES:-8}
CP_SIZE=${CP_SIZE:-8}
DATA=${DATA:-dapo}
RESPONSE_LEN=${RESPONSE_LEN:-8192}
PROMPT_LEN=${PROMPT_LEN:-1024}
if [ "${DATA}" = swe ]; then CTX=${CTX:-65536}; else CTX=$(( RESPONSE_LEN + PROMPT_LEN )); fi
# Small per-GPU token budgets (context/CP = 1152) cut a step into ~90 microbatches and ran at ~5 TFLOPS/GPU.
MAX_TOKENS_PER_GPU=${MAX_TOKENS_PER_GPU:-8192}
ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-16}
N_SAMPLES=${N_SAMPLES:-16}
GBS=$(( ROLLOUT_BATCH_SIZE * N_SAMPLES ))
# MLPerf rule: LR = 1e-6 * sqrt(GBS/256) to 10 decimals of its mantissa, clip = 0.125 * sqrt(256/GBS) to 11
# decimal places (GBS 512: 1.4142135624e-6 and 0.08838834765).
LR=$(python3 -c "print(f'{1e-6 * (${GBS}/256) ** 0.5:.10e}')")
CLIP=$(python3 -c "print(round(0.125 * (256/${GBS}) ** 0.5, 11))")

case "${TRAIN_NODES}" in
  8) PP_ARGS=(--pipeline-model-parallel-size 8 --decoder-first-pipeline-num-layers 6 --decoder-last-pipeline-num-layers 6) ;;
  4) PP_ARGS=(--pipeline-model-parallel-size 4) ;;
  *) echo "TRAIN_NODES must be 4 or 8 (60 layers, one pipeline stage per node)" >&2; exit 1 ;;
esac
EP_SIZE=8
RECOMPUTE_ARGS=(--recompute-granularity full --recompute-method uniform --recompute-num-layers 1)
GRAD_ARGS=(--accumulate-allreduce-grads-in-fp32)
TRAIN_NCCL_ENV={}
# TRAIN_LAYOUT=cp16pp4 (8 trainer nodes, with CPU_ADAM=0 and bf16 moments): PP4 with 12/16/16/16 layers, CP16, EP16,
# no recompute, bf16 main grads, 4096 tokens per GPU (a 65,536-token sample still fits one CP16 microbatch), and
# 32 RCCL channels (trainer and SGLang), which frees the ~35-45 GB per GPU that 112 channels hold outside PyTorch.
# Stage 1 has about 2 GiB headroom; TRAIN_NCCL_CHANNELS=16 is the untested next lever.
if [ "${TRAIN_LAYOUT:-}" = cp16pp4 ]; then
  [ "${TRAIN_NODES}" = 8 ] || { echo "TRAIN_LAYOUT=cp16pp4 needs TRAIN_NODES=8" >&2; exit 1; }
  PP_ARGS=(--pipeline-model-parallel-size 4 --decoder-first-pipeline-num-layers 12 --decoder-last-pipeline-num-layers 16)
  CP_SIZE=16 EP_SIZE=16 MAX_TOKENS_PER_GPU=4096
  RECOMPUTE_ARGS=()
  GRAD_ARGS=(--main-grads-dtype bf16)
  TRAIN_NCCL_ENV="{\"NCCL_MIN_NCHANNELS\": \"${TRAIN_NCCL_CHANNELS:-32}\"}"
  # The weight-sync broadcast group spans trainer and SGLang ranks; a trainer-only channel count fails its first
  # broadcast with "Message truncated", so the runtime env (all actors, SGLang included) carries the same value.
  export NCCL_MIN_NCHANNELS=${TRAIN_NCCL_CHANNELS:-32}
fi

cd ${MILES_DIR}
if [ "${DATA}" = swe ]; then
  source ${MILES_DIR}/examples/primus/mlperf_rl_mi300/swe/swe_args.sh
  TASK_ARGS=("${SWE_ARGS[@]}" --rollout-max-response-len ${RESPONSE_LEN})
else
  TASK_ARGS=(--prompt-data ${ROOT}/data/dapo-math-17k/dapo-math-17k.jsonl --input-key prompt --label-key label
    --apply-chat-template --apply-chat-template-kwargs '{"enable_thinking": false}' --rollout-shuffle --rm-type math
    --rollout-max-response-len ${RESPONSE_LEN} --rollout-max-prompt-len ${PROMPT_LEN} --rollout-temperature 1.0)
fi
# CKPT_DIR saves weights-only checkpoints there every SAVE_INTERVAL steps (async) and resumes from the latest one.
#   Adam state is not saved (5.5 TB with FP32 moments), so a resumed run restarts Adam from zero moments.
#   save_interval next to CKPT_DIR, when present, overrides SAVE_INTERVAL: requeued and queued jobs keep the
#   environment they were submitted with, but read this script and that file fresh.
#   finetune=false below: Primus' pre_trainer.yaml defaults finetune to true, which makes Megatron load a resumed
#   checkpoint at iteration 0, so the run restarts its rollout ids and data position (fresh runs set it themselves).
CKPT_ARGS=()
if [ -n "${CKPT_DIR:-}" ]; then
  [ -s $(dirname ${CKPT_DIR})/save_interval ] && SAVE_INTERVAL=$(cat $(dirname ${CKPT_DIR})/save_interval)
  # SAVE_INTERVAL=0 resumes from the latest checkpoint but saves none: Megatron requires --save-interval with --save.
  CKPT_ARGS=(--load ${CKPT_DIR})
  # Megatron drops --async-save for dist checkpoints without --use-persistent-ckpt-worker.
  [ "${SAVE_INTERVAL:-2}" != 0 ] && CKPT_ARGS+=(--save ${CKPT_DIR} --save-interval ${SAVE_INTERVAL:-2} --async-save
    --use-persistent-ckpt-worker --keep-recent-checkpoints ${KEEP_CKPTS:-2}
    --keep-checkpoint-every $(( ${SAVE_INTERVAL:-2} * 500 )))
  # SAVE_TRIGGER: a file whose appearance makes Miles save (synchronously) after the current step, e.g. shortly
  # before the job's time limit. With SAVE_INTERVAL=0 that is the only save besides the run's last step.
  if [ -n "${SAVE_TRIGGER:-}" ]; then
    [ "${SAVE_INTERVAL:-2}" = 0 ] && CKPT_ARGS+=(--save ${CKPT_DIR} --save-interval 1000000)
    CKPT_ARGS+=(--save-trigger-sentinel ${SAVE_TRIGGER})
  fi
  [ -s $(dirname ${CKPT_DIR})/sglang_custom_ar ] && SGLANG_CUSTOM_AR=$(cat $(dirname ${CKPT_DIR})/sglang_custom_ar)
fi
# SGLang custom all-reduce stays off unless SGLANG_CUSTOM_AR=1 (or a sglang_custom_ar file next to CKPT_DIR says 1):
# with it on, 2 of 3 Qwen3.5-35B TP4 smoke runs (Dec 15) hung in their first CUDA graph capture.
CUSTOM_AR_ARGS=(--sglang-disable-custom-all-reduce)
[ "${SGLANG_CUSTOM_AR:-0}" = 1 ] && CUSTOM_AR_ARGS=()
ROUTER_ARGS=()
if [ "${ROUTER:-sglang}" = infera ]; then
  export PYTHONPATH=${INFERA_DIR:-${ROOT}/work/Infera}:${INFERA_DEPS:-${ROOT}/work/infera-deps}:${PYTHONPATH}
  [ "${PD:-0}" = 1 ] && DEFAULT_ROUTERS=4 || DEFAULT_ROUTERS=1
  ROUTER_ARGS=(--router infera --infera-num-routers ${INFERA_ROUTERS:-${DEFAULT_ROUTERS}})
fi
read -r -a MODEL_ARGS <<<"$(python3 -c "from miles.utils.external_utils.model_args_utils import load_model_args; print(load_model_args('qwen3.5-397B-A17B'))")"
[ ${#MODEL_ARGS[@]} -gt 10 ] || { echo "empty model args"; exit 1; }

export PYTHONUNBUFFERED=1 CUDA_DEVICE_MAX_CONNECTIONS=1 HSA_NO_SCRATCH_RECLAIM=1
export RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES=1 RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1
export SGLANG_USE_AITER=1 HIP_FORCE_DEV_KERNARG=1 AITER_ONLINE_TUNE=0
export SGLANG_DISABLE_MULTIMEM_AG=1
# scripts/patches/fla_autotune_nb.py: stop fla re-autotuning GDN conv/norm kernels for every new microbatch size.
export FLA_AUTOTUNE_IGNORE_NB=${FLA_AUTOTUNE_IGNORE_NB:-1}
# MILES_WS_DEBUG_DIR: weight-sync debug records (miles/utils/ws_debug.py, ws_debug/sitecustomize.py) and
# RCCL warnings, one file per host and process. Records only; changes no setting. WS_DEBUG_NCCL_INFO=1 also logs
# every RCCL init and device allocation (a few MB per process). WS_DEBUG_FAULTHANDLER=1 adds fatal-signal tracebacks.
if [ -n "${MILES_WS_DEBUG_DIR:-}" ]; then
  mkdir -p ${MILES_WS_DEBUG_DIR}
  export PYTHONPATH=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/ws_debug:${PYTHONPATH}
  export NCCL_DEBUG=WARN NCCL_DEBUG_FILE=${MILES_WS_DEBUG_DIR}/rccl.%h.%p.log
  [ "${WS_DEBUG_NCCL_INFO:-0}" = 1 ] && export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,ALLOC
fi
PROFILE_ARGS=()
if [ "${PROFILE:-0}" = 1 ]; then
  export TORCH_LOGS=recompiles TRITON_PRINT_AUTOTUNING=1 AITER_LOG_MORE=1
  PROFILE_ARGS=(--use-pytorch-profiler --profile-target train_overall --profile-ranks ${PROFILE_RANKS:-0}
    --profile-step-start ${PROFILE_STEP_START:-1} --profile-step-end ${PROFILE_STEP_END:-4}
    --tensorboard-dir ${ROOT}/logs/prof-${RUN_TAG:-run})
fi
export MILES_SGLANG_DUMMY_LOAD=${MILES_SGLANG_DUMMY_LOAD:-1}
export NCCL_SOCKET_IFNAME=${SOCKET_IFNAME} GLOO_SOCKET_IFNAME=${SOCKET_IFNAME} TP_SOCKET_IFNAME=${SOCKET_IFNAME}
export NCCL_IB_HCA=mlx5_0,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_7,mlx5_8,mlx5_9 NCCL_IB_GID_INDEX=3
export MASTER_ADDR=$(hostname -I | awk '{print $1}')
PD_ARGS=()
if [ "${PD:-0}" = 1 ]; then
  [ "${ROUTER:-sglang}" = infera ] || { echo "PD=1 needs ROUTER=infera" >&2; exit 1; }
  PREFILL_GPUS=$(( ${PD_PREFILL_ENGINES:-6} * 8 ))
  # A prefill engine keeps the prefix cache of every session routed to it (about 75 at 6 prefill engines), so
  # it gets the decode CUDA-graph memory and most of the linear-attention state pool as full-attention KV.
  PD_SGLANG_CONFIG=$(base64 -w0 <<EOF
sglang:
  - name: default
    server_groups:
      - worker_type: prefill
        num_gpus: ${PREFILL_GPUS}
        overrides:
          mem_fraction_static: ${PD_PREFILL_MEM_FRACTION:-0.75}
          mamba_full_memory_ratio: ${PD_PREFILL_MAMBA_RATIO:-0.3}
      - worker_type: decode
        num_gpus: $(( ROLLOUT_NODES * 8 - PREFILL_GPUS ))
EOF
)
  PD_ARGS=(--sglang-config base64:${PD_SGLANG_CONFIG} --pd-pause-mode ${PD_PAUSE_MODE:-in_place}
    --sglang-disaggregation-transfer-backend ${PD_TRANSFER_BACKEND:-mooncake}
    --sglang-disaggregation-ib-device ${NCCL_IB_HCA})
fi
export no_proxy=127.0.0.1,${MASTER_ADDR}

# TRAIN_PROF_DIR: per-rank trainer phase times and memory peaks (miles/utils/trainer_prof.py), trainer only.
TRAIN_ENV_VARS=$(TRAIN_NCCL_ENV="${TRAIN_NCCL_ENV}" python3 -c 'import json,os
env = {"PYTHONPATH": os.environ["TURBO_PYTHONPATH"] + ":" + os.environ["PYTHONPATH"], **json.loads(os.environ["TRAIN_NCCL_ENV"])}
if os.environ.get("TRAIN_PROF_DIR"):
    env["MILES_PROF_DIR"] = os.environ["TRAIN_PROF_DIR"]
print(json.dumps(env))')
RUNTIME_ENV_JSON=$(python3 - <<'EOF'
import json, os
prefixes = ("SGLANG_", "NCCL_", "GLOO_", "TP_SOCKET_", "RAY_EXPERIMENTAL_", "PRIMUS_", "MILES_", "AITER_", "HSA_", "HIP_",
            "FLA_", "TRITON_", "TORCH_LOGS", "HIPBLASLT_", "NEMO_GYM_", "SWE_")
keys = ["PYTHONPATH", "LD_LIBRARY_PATH", "PATH", "CUDA_DEVICE_MAX_CONNECTIONS", "MASTER_ADDR", "no_proxy",
        "PYTHONUNBUFFERED", "TRITON_CACHE_DIR", "HF_HOME"]
print(json.dumps({"env_vars": {k: v for k, v in os.environ.items() if k in keys or k.startswith(prefixes)}}))
EOF
)

# CPU_ADAM=0 keeps the Adam state on the GPU (bf16 moments, MILES_EXTRA_ARGS) instead of offloading it to the host.
# MILES_EXTRA_ARGS: extra train_async.py flags, word-split.
OPT_OFFLOAD_ARGS=(--optimizer-cpu-offload --overlap-cpu-optimizer-d2h-h2d)
[ "${CPU_ADAM:-1}" = 0 ] && OPT_OFFLOAD_ARGS=()

ray job submit --address=http://127.0.0.1:8265 --runtime-env-json="${RUNTIME_ENV_JSON}" -- \
  python3 ${MILES_DIR}/train_async.py --fully-async \
  "${MODEL_ARGS[@]}" \
  --primus-config ${MILES_DIR}/examples/primus/qwen3.5-397B-A17B-bf16-rl.yaml --primus-path ${PRIMUS_DIR} \
  --train-backend megatron \
  --hf-checkpoint ${HF_CKPT} --ref-load ${REF_CKPT} --megatron-to-hf-mode raw \
  "${TASK_ARGS[@]}" "${ROUTER_ARGS[@]}" "${PD_ARGS[@]}" "${CKPT_ARGS[@]}" \
  --num-rollout ${NUM_ROLLOUT:-10} --rollout-batch-size ${ROLLOUT_BATCH_SIZE} --n-samples-per-prompt ${N_SAMPLES} \
  --global-batch-size ${GBS} \
  --max-seq-len ${CTX} \
  --advantage-estimator grpo --kl-coef 0.00 --entropy-coef 0.00 --eps-clip 0.2 --eps-clip-high 0.28 \
  --use-tis \
  --use-rollout-routing-replay \
  --optimizer adam --lr ${LR} --lr-decay-style constant --weight-decay 0.0 \
  --adam-beta1 0.9 --adam-beta2 0.999 --clip-grad ${CLIP} \
  "${OPT_OFFLOAD_ARGS[@]}" --use-precision-aware-optimizer \
  --no-save-optim --no-load-optim \
  --tensor-model-parallel-size 1 "${PP_ARGS[@]}" \
  --context-parallel-size ${CP_SIZE} --qkv-format thd \
  --use-dynamic-batch-size --max-tokens-per-gpu ${MAX_TOKENS_PER_GPU} \
  --primus-override seq_length=$(( MAX_TOKENS_PER_GPU * CP_SIZE )) finetune=false \
  --expert-model-parallel-size ${EP_SIZE} --expert-tensor-parallel-size 1 \
  --linear-attention-backend fla \
  "${RECOMPUTE_ARGS[@]}" \
  --micro-batch-size 1 --no-gradient-accumulation-fusion \
  --attention-dropout 0.0 --hidden-dropout 0.0 \
  "${GRAD_ARGS[@]}" --attention-softmax-in-fp32 --calculate-per-token-loss \
  --distributed-timeout-minutes 60 \
  --rollout-num-gpus-per-engine 8 --update-weights-timeout 3600 \
  --sglang-mem-fraction-static ${SGLANG_MEM_FRACTION:-0.75} --sglang-kv-cache-dtype bfloat16 \
  ${ASYNC_MAX_CONCURRENT_SAMPLES:+--async-max-concurrent-samples ${ASYNC_MAX_CONCURRENT_SAMPLES}} \
  "${CUSTOM_AR_ARGS[@]}" --sglang-cuda-graph-max-bs-decode 64 \
  --sglang-context-length ${CTX} \
  --actor-num-nodes ${TRAIN_NODES} --actor-num-gpus-per-node 8 --num-gpus-per-node 8 \
  --rollout-num-gpus $(( ROLLOUT_NODES * 8 )) \
  --train-env-vars "${TRAIN_ENV_VARS}" \
  "${PROFILE_ARGS[@]}" ${MILES_EXTRA_ARGS} "$@"
