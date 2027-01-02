#!/bin/bash
# Qwen3.5-397B-A17B GRPO on MI355X, 4 trainer + 4 SGLang nodes by default, run inside the Ray head container.
#   Trainer: Primus/Megatron BF16, TP1 PP8 (6/8x6/6 layers) on 8 nodes or PP4 on 4 (PP_LAST_LAYERS), EP8, CP8 folded
#            onto EP's GPUs (THD, zigzag CP), dynamic batching, distributed Adam offloaded to CPU.
#   Rollout: one SGLang engine per rollout node (TP8, BF16 weights + KV). Engines start from dummy weights; train_async.py pushes
#            the trainer weights before the first rollout. SGLANG_LOCAL_WEIGHTS=1 loads the real HF weights from
#            node-local NVMe instead (run16.sbatch stages them; ~8 min TP8 load vs ~1.7 h from NFS).
#   fully async, rollout routing replay (R3).
# DATA=dapo (default) is the pipeline check. DATA=swe is the MLPerf SWE task (64K context, 16 samples per prompt):
#   rollouts through the session server to NeMo Gym swe_agents (swe/swe_args.sh; Gym must be up at NEMO_GYM_URL).
# ROUTER=infera puts AMD Infera in front of the SGLang engines (--router infera) instead of sgl-router; Infera
#   (INFERA_DIR) and its pure-Python dependencies (INFERA_DEPS) go on PYTHONPATH.
set -euo pipefail
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/env.sh"
# Spur's srun hands a step's output over only when the step ends, so a failed or preempted run would leave no log:
# also write one to NFS as it runs (ttt397.sbatch reads this one).
[ -n "${RUN_TAG:-}" ] && exec > >(tee -a ${ROOT}/logs/run397-${RUN_TAG}.live.log) 2>&1
HF_CKPT=${HF_CKPT:-${HF_397B}}
if [ "${SGLANG_LOCAL_WEIGHTS:-0}" = 1 ]; then
  HF_CKPT=${LOCAL_HF_CKPT:-${LOCAL_ROOT}/models/Qwen3.5-397B-A17B}
  export MILES_SGLANG_DUMMY_LOAD=0
fi
REF_CKPT=${REF_CKPT:-${ROOT}/models/Qwen3.5-397B-A17B_torch_dist}
TRAIN_NODES=${TRAIN_NODES:-4}
ROLLOUT_NODES=${ROLLOUT_NODES:-4}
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

# PP_SIZE (with optional PP_FIRST_LAYERS / PP_LAST_LAYERS) and EP_SIZE (8) override the per-TRAIN_NODES layouts below.
EP_SIZE=${EP_SIZE:-8}
if [ -n "${PP_SIZE:-}" ]; then
  PP_ARGS=(--pipeline-model-parallel-size ${PP_SIZE})
  [ -n "${PP_FIRST_LAYERS:-}" ] && PP_ARGS+=(--decoder-first-pipeline-num-layers ${PP_FIRST_LAYERS})
  [ -n "${PP_LAST_LAYERS:-}" ] && [ "${PP_SIZE}" -gt 1 ] && PP_ARGS+=(--decoder-last-pipeline-num-layers ${PP_LAST_LAYERS})
else case "${TRAIN_NODES}" in
  8) PP_ARGS=(--pipeline-model-parallel-size 8 --decoder-first-pipeline-num-layers 6 --decoder-last-pipeline-num-layers 6) ;;
  # PP_LAST_LAYERS=14: on MI355 the last stage also holds the 248K-vocab logits and ran out of HBM at 15 layers;
  # the first stage takes the layer it gives up (16/15/15/14).
  4) PP_ARGS=(--pipeline-model-parallel-size 4)
     if [ -n "${PP_LAST_LAYERS:-}" ]; then
       PP_ARGS+=(--decoder-first-pipeline-num-layers $(( 30 - PP_LAST_LAYERS )) --decoder-last-pipeline-num-layers ${PP_LAST_LAYERS})
     fi ;;
  *) echo "TRAIN_NODES must be 4 or 8 (60 layers, one pipeline stage per node), or set PP_SIZE" >&2; exit 1 ;;
esac; fi
# PP_LAYOUT: Megatron's explicit per-stage layout (E embedding, t decoder layer, L loss, | between stages), for splits
# the first/last counts cannot give, such as 15/15/16/14 ("Et*15|t*15|t*16|t*14L").
if [ -n "${PP_LAYOUT:-}" ]; then
  PP_ARGS=(--pipeline-model-parallel-size $(( $(tr -cd '|' <<<"$PP_LAYOUT" | wc -c) + 1 )) --pipeline-model-parallel-layout "$PP_LAYOUT")
fi

cd ${MILES_DIR}
if [ "${DATA}" = swe ]; then
  source ${SCRIPTS}/swe/swe_args.sh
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
# CUDA_GRAPH_BS (256): decode CUDA graphs up to this many running requests per engine. A 4-engine SWE run holds
# about 128 per engine; past the graphs' cap each decode step paid about 60 ms more in kernel launches (crusoe8r2).
# PREFILL_GRAPH (breakable): CUDA graphs for prefill too ("disabled" for none). PREFILL_DECODE_INTERVAL (8): decode
# steps between prefill batches, so prefills batch up instead of running one or two requests at a time. On one TP8
# engine under agent-like load (112 sessions x 20 turns) the two cut prefill GPU time 58% and wall time 25%.
PREFILL_ARGS=(--sglang-cuda-graph-backend-prefill ${PREFILL_GRAPH:-breakable}
              --sglang-prefill-decode-interval ${PREFILL_DECODE_INTERVAL:-8})
# MXFP8_EXPERTS=1: the engines quantize the routed experts to MXFP8 as they load and as each weight update arrives
# (patches/sglang_mxfp8_experts.py); everything else, the shared expert included, stays BF16. Off by default.
# MXFP8_SEND=1 as well: the trainer quantizes the experts before it gathers and sends them, in about half the bytes.
MXFP8_ARGS=()
if [ "${MXFP8_EXPERTS:-0}" = 1 ]; then
  export SGLANG_ROUTED_EXPERTS_MXFP8=1
  MXFP8_ARGS=(--sglang-disable-shared-experts-fusion)
  [ "${MXFP8_SEND:-0}" = 1 ] && MXFP8_ARGS+=(--rollout-routed-expert-format mxfp8)
elif [ "${MXFP8_SEND:-0}" = 1 ]; then
  echo "MXFP8_SEND=1 needs MXFP8_EXPERTS=1" >&2; exit 1
fi
# WEIGHT_TRANSFER_MODE=p2p: each sending trainer rank writes the engines' published weights by Mooncake RDMA over the
# same ionic NICs as RCCL, in place of the NCCL broadcast. P2P_CHECKSUM=1 (default) hashes every write on both ends.
WT_ARGS=()
if [ "${WEIGHT_TRANSFER_MODE:-broadcast}" = p2p ]; then
  export MOONCAKE_PROTOCOL=rdma MOONCAKE_DEVICE=${IB_HCA} MC_GID_INDEX=${IB_GID_INDEX}
  export MILES_P2P_PAGEABLE_BUFFER=${MILES_P2P_PAGEABLE_BUFFER:-1}
  WT_ARGS=(--update-weight-transfer-mode p2p --p2p-transport mooncake
           --sglang-remote-instance-weight-loader-start-seed-via-transfer-engine)
  [ "${P2P_CHECKSUM:-1}" = 1 ] && WT_ARGS+=(--check-weight-transfer-checksum)
fi
# CPU_ADAM=0: Adam on the GPU (TE FusedAdam, fp32 masters kept as int16 remainders of the bf16 params) instead of
# on the CPU. RECOMPUTE=0: keep all activations instead of recomputing each layer in backward; at PP4 on 4 trainer
# nodes (8192 tokens/GPU) stage 0 ran out of HBM in the actor forward with Adam on either side. R3=0: no rollout
# routing replay (train-only probes with synthetic data have no routed experts to replay).
OPTIM_ARGS=(--use-precision-aware-optimizer)
[ "${CPU_ADAM:-1}" = 1 ] && OPTIM_ARGS+=(--optimizer-cpu-offload --overlap-cpu-optimizer-d2h-h2d)
# ADAM_STATE_OFFLOAD=1 (with CPU_ADAM=0): Adam runs on the GPU, but its moments and master weights stay in pinned CPU
# memory between updates and come back in ADAM_STATE_CHUNK_MB chunks during the step.
[ "${ADAM_STATE_OFFLOAD:-0}" = 1 ] && OPTIM_ARGS+=(--chunked-optimizer-state-offload --optimizer-state-offload-fraction 1
                                                   --optimizer-state-offload-chunk-size-mb ${ADAM_STATE_CHUNK_MB:-256})
RECOMPUTE_ARGS=()
[ "${RECOMPUTE:-1}" = 1 ] && RECOMPUTE_ARGS=(--recompute-granularity full --recompute-method uniform --recompute-num-layers 1)
# RECOMPUTE=selective recomputes only RECOMPUTE_MODULES (comma-separated Megatron names: layernorm core_attn moe_act shared_experts ...);
# "gdn" turns on --linear-attention-recompute instead, since the GDN layers are miles' own and not Megatron's.
if [ "${RECOMPUTE:-1}" = selective ]; then
  M=${RECOMPUTE_MODULES:-layernorm,core_attn,gdn,moe_act,shared_experts}; read -r -a MODS <<<"${M//,/ }"
  MEG_MODS=(); for m in "${MODS[@]}"; do [ "$m" = gdn ] && RECOMPUTE_ARGS+=(--linear-attention-recompute) || MEG_MODS+=("$m"); done
  RECOMPUTE_ARGS+=(--recompute-granularity selective --recompute-modules "${MEG_MODS[@]}")
fi
R3_ARGS=()
[ "${R3:-1}" = 1 ] && R3_ARGS=(--use-rollout-routing-replay)
# ROUTED_EXPERTS_ZSTD=1: the engines send routed experts zstd-compressed and rollout keeps the rows in the narrow
# dtype (int16 for 512 experts), halving the replay indices every trainer rank fetches; the trainer widens them.
[ "${R3:-1}" = 1 ] && [ "${ROUTED_EXPERTS_ZSTD:-0}" = 1 ] && R3_ARGS+=(--sglang-routed-experts-encoding zstd)
# SKIP_LOGPROB_PASS=1: no separate actor forward for the old-policy log-probs; the policy loss reuses the detached
# log-probs of its own training forward (ratio exactly 1). Needs one optimizer step per rollout (GBS = whole batch).
LOGPROB_ARGS=()
[ "${SKIP_LOGPROB_PASS:-0}" = 1 ] && LOGPROB_ARGS=(--skip-actor-forward-only)
ROUTER_ARGS=()
if [ "${ROUTER:-sglang}" = infera ]; then
  export PYTHONPATH=${INFERA_DIR:-${ROOT}/work/Infera}:${INFERA_DEPS:-${ROOT}/work/infera-deps}:${PYTHONPATH}
  ROUTER_ARGS=(--router infera)
fi
read -r -a MODEL_ARGS <<<"$(python3 -c "from miles.utils.external_utils.model_args_utils import load_model_args; print(load_model_args('qwen3.5-397B-A17B'))")"
[ ${#MODEL_ARGS[@]} -gt 10 ] || { echo "empty model args"; exit 1; }
# PERMUTE_FUSION=0: on MI355 the fused MoE _permute_kernel memory-faulted on a GBS-512 step (32x16, 4K responses).
if [ "${PERMUTE_FUSION:-1}" = 0 ]; then
  for i in "${!MODEL_ARGS[@]}"; do [ "${MODEL_ARGS[$i]}" = --moe-permute-fusion ] && unset 'MODEL_ARGS[i]'; done
  MODEL_ARGS=("${MODEL_ARGS[@]}")
fi

export PYTHONUNBUFFERED=1 CUDA_DEVICE_MAX_CONNECTIONS=1 HSA_NO_SCRATCH_RECLAIM=1
export RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES=1 RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1
export SGLANG_USE_AITER=1 HIP_FORCE_DEV_KERNARG=1 AITER_ONLINE_TUNE=0
export SGLANG_DISABLE_MULTIMEM_AG=1
# scripts/patches/fla_autotune_nb.py: stop fla re-autotuning GDN conv/norm kernels for every new microbatch size.
export FLA_AUTOTUNE_IGNORE_NB=${FLA_AUTOTUNE_IGNORE_NB:-1}
# MILES_WS_DEBUG_DIR: weight-sync debug records (miles/utils/ws_debug.py, scripts/ws_debug/sitecustomize.py) and
# RCCL warnings, one file per host and process. Records only; changes no setting.
if [ -n "${MILES_WS_DEBUG_DIR:-}" ]; then
  mkdir -p ${MILES_WS_DEBUG_DIR}
  export PYTHONPATH=${SCRIPTS}/ws_debug:${PYTHONPATH}
  export NCCL_DEBUG=WARN NCCL_DEBUG_FILE=${MILES_WS_DEBUG_DIR}/rccl.%h.%p.log
fi
PROFILE_ARGS=()
if [ "${PROFILE:-0}" = 1 ]; then
  # PROFILE_VERBOSE=0: the torch trace only, without the compile, autotune and aiter logging.
  [ "${PROFILE_VERBOSE:-1}" = 1 ] && export TORCH_LOGS=recompiles TRITON_PRINT_AUTOTUNING=1 AITER_LOG_MORE=1
  # PROFILE_RANKS: comma-separated global ranks.
  PROFILE_RANK_LIST=${PROFILE_RANKS:-0}
  PROFILE_ARGS=(--use-pytorch-profiler --profile-target train_overall --profile-ranks ${PROFILE_RANK_LIST//,/ }
    --profile-step-start ${PROFILE_STEP_START:-1} --profile-step-end ${PROFILE_STEP_END:-4}
    --tensorboard-dir ${ROOT}/logs/prof-${RUN_TAG:-run})
fi
export MILES_SGLANG_DUMMY_LOAD=${MILES_SGLANG_DUMMY_LOAD:-1}
export NCCL_SOCKET_IFNAME=${SOCKET_IFNAME} GLOO_SOCKET_IFNAME=${SOCKET_IFNAME} TP_SOCKET_IFNAME=${SOCKET_IFNAME}
export NCCL_IB_HCA=${IB_HCA} NCCL_IB_GID_INDEX=${IB_GID_INDEX}
export MASTER_ADDR=$(hostname -I | awk '{print $1}')
export no_proxy=127.0.0.1,${MASTER_ADDR}

TRAIN_ENV_VARS=$(python3 -c 'import json,os; print(json.dumps({"PYTHONPATH": ":".join(p for p in (os.environ.get("TURBO_PYTHONPATH", ""), os.environ["PYTHONPATH"]) if p)}))')
RUNTIME_ENV_JSON=$(python3 - <<'EOF'
import json, os
prefixes = ("SGLANG_", "NCCL_", "GLOO_", "TP_SOCKET_", "RAY_EXPERIMENTAL_", "PRIMUS_", "MILES_", "AITER_", "HSA_", "HIP_",
            "FLA_", "TRITON_", "TORCH_LOGS", "HIPBLASLT_", "NEMO_GYM_", "SWE_", "MOONCAKE_", "MC_")
keys = ["PYTHONPATH", "LD_LIBRARY_PATH", "PATH", "CUDA_DEVICE_MAX_CONNECTIONS", "MASTER_ADDR", "no_proxy",
        "PYTHONUNBUFFERED", "TRITON_CACHE_DIR", "HF_HOME", "PYTORCH_HIP_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF", "RAY_DEDUP_LOGS"]
print(json.dumps({"env_vars": {k: v for k, v in os.environ.items() if k in keys or k.startswith(prefixes)}}))
EOF
)

ray_job_run --runtime-env-json="${RUNTIME_ENV_JSON}" -- \
  python3 ${MILES_DIR}/train_async.py --fully-async \
  "${MODEL_ARGS[@]}" \
  --primus-config ${MILES_DIR}/examples/primus/qwen3.5-397B-A17B-bf16-rl.yaml --primus-path ${PRIMUS_DIR} \
  --train-backend megatron \
  --hf-checkpoint ${HF_CKPT} --ref-load ${REF_CKPT} --megatron-to-hf-mode raw \
  "${TASK_ARGS[@]}" "${ROUTER_ARGS[@]}" "${CKPT_ARGS[@]}" \
  --num-rollout ${NUM_ROLLOUT:-10} --rollout-batch-size ${ROLLOUT_BATCH_SIZE} --n-samples-per-prompt ${N_SAMPLES} \
  --global-batch-size ${GBS} \
  --max-seq-len ${CTX} \
  --advantage-estimator grpo --kl-coef 0.00 --entropy-coef 0.00 --eps-clip 0.2 --eps-clip-high 0.28 \
  --use-tis \
  "${R3_ARGS[@]}" "${LOGPROB_ARGS[@]}" \
  --optimizer adam --lr ${LR} --lr-decay-style constant --weight-decay 0.0 \
  --adam-beta1 0.9 --adam-beta2 0.999 --clip-grad ${CLIP} \
  "${OPTIM_ARGS[@]}" \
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
  --accumulate-allreduce-grads-in-fp32 --attention-softmax-in-fp32 --calculate-per-token-loss \
  --distributed-timeout-minutes 60 \
  --rollout-num-gpus-per-engine 8 --update-weights-timeout 3600 \
  --sglang-mem-fraction-static ${SGLANG_MEM_FRACTION:-0.75} --sglang-kv-cache-dtype bfloat16 \
  ${ASYNC_MAX_CONCURRENT_SAMPLES:+--async-max-concurrent-samples ${ASYNC_MAX_CONCURRENT_SAMPLES}} \
  "${CUSTOM_AR_ARGS[@]}" --sglang-cuda-graph-max-bs-decode ${CUDA_GRAPH_BS:-256} "${PREFILL_ARGS[@]}" "${MXFP8_ARGS[@]}" "${WT_ARGS[@]}" \
  --sglang-context-length ${CTX} \
  --actor-num-nodes ${TRAIN_NODES} --actor-num-gpus-per-node 8 --num-gpus-per-node 8 \
  --rollout-num-gpus $(( ROLLOUT_NODES * 8 )) \
  --train-env-vars "${TRAIN_ENV_VARS}" \
  "${PROFILE_ARGS[@]}" "$@"
