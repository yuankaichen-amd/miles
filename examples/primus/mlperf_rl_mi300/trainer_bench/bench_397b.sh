#!/bin/bash
# Train-only Qwen3.5-397B benchmark, run inside the Ray head container (bench.sbatch starts it).
# Same trainer flags as job 656867 (run_397b.sh), but train.py replays synthetic 656867-shaped batches
# (make_batch.py, --load-debug-rollout-data), so no SGLang, no Gym and no weight sync.
#
# Layout knobs (defaults = 656867: 8 nodes, TP1 PP8 6/8x6/6, CP8, EP8, ETP1):
#   NODES      trainer nodes (8 GPUs each)
#   LAYERS     model depth; 60 is the real model. Fewer layers build a slice of it (6 GDN + 2 full attention per 8
#              layers, as on a middle 656867 stage) with random weights.
#   PP / PP_FIRST / PP_LAST / VPP, TP, CP, EP, ETP
#   LOAD_CKPT  1: load the real torch_dist weights (needs LAYERS=60)
# Step knobs:
#   CPU_ADAM (1)  MOM_DTYPE (fp32|bf16)  RECOMPUTE (full|selective|none)  RECOMPUTE_MODULES  RECOMPUTE_LAYERS (1)
#   GRAD_FP32 (1: --accumulate-allreduce-grads-in-fp32; 0: bf16 grad buffers and main grads)
#   MAX_TOKENS_PER_GPU (8192)  NUM_STEPS (3)  BATCH_DIR (synthetic batches)  TAG (output dir name)
# Extra Miles/Megatron flags go after the script name.
set -euo pipefail
R=/shared_inference/yuankach/mlperf-rl
source $R/scripts/env.sh
export MILES_DIR=${MILES_DIR_OVERRIDE:-$R/work/miles-prof}
NODES=${NODES:-8}
LAYERS=${LAYERS:-60}
PP=${PP:-8}
TP=${TP:-1}
CP=${CP:-8}
EP=${EP:-8}
ETP=${ETP:-1}
MAX_TOKENS_PER_GPU=${MAX_TOKENS_PER_GPU:-8192}
NUM_STEPS=${NUM_STEPS:-3}
BATCH_DIR=${BATCH_DIR:-$R/work/trainer-bench/batch-656867}
TAG=${TAG:-bench}
OUT=$R/work/trainer-bench/runs/$TAG
mkdir -p $OUT
HF_CKPT=${MODELS}/Qwen/Qwen3.5-397B-A17B
REF_CKPT=$R/models/Qwen3.5-397B-A17B_torch_dist

cd ${MILES_DIR}
read -r -a MODEL_ARGS <<<"$(python3 -c "from miles.utils.external_utils.model_args_utils import load_model_args; print(load_model_args('qwen3.5-397B-A17B'))")"
[ ${#MODEL_ARGS[@]} -gt 10 ] || { echo "empty model args"; exit 1; }
LAYER_ARGS=()
if [ "$LAYERS" != 60 ]; then
  LAYER_ARGS=(--num-layers $LAYERS --moe-layer-freq "[$(python3 -c "print(','.join(['1']*$LAYERS))")]")
  # HF config of the same model cut to LAYERS layers (Miles checks the depth against it; the spec reads layer_types)
  SLIM=$R/work/trainer-bench/hf-397b-L$LAYERS
  if [ ! -f $SLIM/config.json ]; then
    mkdir -p $SLIM
    for f in $HF_CKPT/*; do case $f in *.safetensors|*/config.json) ;; *) ln -sf $f $SLIM/ ;; esac; done
    python3 - $HF_CKPT/config.json $SLIM/config.json $LAYERS <<'EOF'
import json, sys
c = json.load(open(sys.argv[1])); n = int(sys.argv[3]); t = c["text_config"]
t["num_hidden_layers"] = n; t["layer_types"] = t["layer_types"][:n]
json.dump(c, open(sys.argv[2], "w"), indent=1)
EOF
  fi
  HF_CKPT=$SLIM
fi

PP_ARGS=(--pipeline-model-parallel-size $PP)
[ -n "${PP_FIRST:-}" ] && PP_ARGS+=(--decoder-first-pipeline-num-layers $PP_FIRST)
[ -n "${PP_LAST:-}" ] && PP_ARGS+=(--decoder-last-pipeline-num-layers $PP_LAST)
[ -n "${VPP:-}" ] && PP_ARGS+=(--num-layers-per-virtual-pipeline-stage $VPP)

OPT_ARGS=(--use-precision-aware-optimizer)
[ "${CPU_ADAM:-1}" = 1 ] && OPT_ARGS+=(--optimizer-cpu-offload --overlap-cpu-optimizer-d2h-h2d)
[ "${MOM_DTYPE:-fp32}" = bf16 ] && OPT_ARGS+=(--exp-avg-dtype bf16 --exp-avg-sq-dtype bf16)

# GAF=1 lets TE accumulate weight grads straight into the main-grad buffer (656867 ran with it off).
GAF_ARGS=--no-gradient-accumulation-fusion
[ "${GAF:-0}" = 1 ] && GAF_ARGS=
GRAD_ARGS=(--accumulate-allreduce-grads-in-fp32)
[ "${GRAD_FP32:-1}" = 0 ] && GRAD_ARGS=(--main-grads-dtype bf16)

case "${RECOMPUTE:-full}" in
  full) RC_ARGS=(--recompute-granularity full --recompute-method uniform --recompute-num-layers ${RECOMPUTE_LAYERS:-1}) ;;
  # RECOMPUTE_MODULES is colon-separated, e.g. moe_act:layernorm
  selective) RC_ARGS=(--recompute-granularity selective ${RECOMPUTE_MODULES:+--recompute-modules ${RECOMPUTE_MODULES//:/ }}) ;;
  none) RC_ARGS=() ;;
esac

# Fresh runs initialize from --ref-load; an empty directory there gives random weights. LOAD_CKPT=1 loads the
# real torch_dist weights (as in 656867).
mkdir -p $OUT/ckpt-empty
CKPT_ARGS=(--ref-load $OUT/ckpt-empty)
[ "${LOAD_CKPT:-0}" = 1 ] && CKPT_ARGS=(--ref-load ${REF_CKPT})

export PYTHONUNBUFFERED=1 CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS:-1} HSA_NO_SCRATCH_RECLAIM=1
export RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES=1 RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1
export HIP_FORCE_DEV_KERNARG=1 AITER_ONLINE_TUNE=0
export FLA_AUTOTUNE_IGNORE_NB=${FLA_AUTOTUNE_IGNORE_NB:-1}
export MILES_PROF_DIR=${MILES_PROF_DIR-$OUT/prof}
export NCCL_SOCKET_IFNAME=${SOCKET_IFNAME} GLOO_SOCKET_IFNAME=${SOCKET_IFNAME} TP_SOCKET_IFNAME=${SOCKET_IFNAME}
export NCCL_IB_HCA=mlx5_0,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_7,mlx5_8,mlx5_9 NCCL_IB_GID_INDEX=3
export MASTER_ADDR=$(hostname -I | awk '{print $1}')
export no_proxy=127.0.0.1,${MASTER_ADDR}
export PYTHONPATH=${MILES_DIR}:${MEGATRON_DIR}:${PRIMUS_DIR}:${SGLANG_DIR}

TRAIN_ENV_VARS=$(python3 -c 'import json,os; print(json.dumps({"PYTHONPATH": os.environ["TURBO_PYTHONPATH"] + ":" + os.environ["PYTHONPATH"]}))')
RUNTIME_ENV_JSON=$(python3 - <<'EOF'
import json, os
prefixes = ("NCCL_", "GLOO_", "TP_SOCKET_", "RAY_EXPERIMENTAL_", "PRIMUS_", "MILES_", "AITER_", "HSA_", "HIP_",
            "FLA_", "TRITON_", "TORCH_", "HIPBLASLT_", "RCCL_", "PYTORCH_", "NVTE_")
keys = ["PYTHONPATH", "LD_LIBRARY_PATH", "PATH", "CUDA_DEVICE_MAX_CONNECTIONS", "MASTER_ADDR", "no_proxy",
        "PYTHONUNBUFFERED", "TRITON_CACHE_DIR", "HF_HOME"]
print(json.dumps({"env_vars": {k: v for k, v in os.environ.items() if k in keys or k.startswith(prefixes)}}))
EOF
)

{
  echo "TAG=$TAG NODES=$NODES LAYERS=$LAYERS TP=$TP PP=$PP PP_FIRST=${PP_FIRST:-} PP_LAST=${PP_LAST:-} VPP=${VPP:-} CP=$CP EP=$EP ETP=$ETP"
  echo "CPU_ADAM=${CPU_ADAM:-1} MOM_DTYPE=${MOM_DTYPE:-fp32} GRAD_FP32=${GRAD_FP32:-1} GAF=${GAF:-0} RECOMPUTE=${RECOMPUTE:-full} RECOMPUTE_MODULES=${RECOMPUTE_MODULES:-} RECOMPUTE_LAYERS=${RECOMPUTE_LAYERS:-1}"
  echo "MAX_TOKENS_PER_GPU=$MAX_TOKENS_PER_GPU NUM_STEPS=$NUM_STEPS LOAD_CKPT=${LOAD_CKPT:-0} BATCH_DIR=$BATCH_DIR"
  echo "extra: $*"
  env | grep -E '^(NCCL_|RCCL_|MILES_PROF|PRIMUS_|HSA_|TORCH_|PYTORCH_|NVTE_)' | sort
} > $OUT/config.txt

ray job submit --address=http://127.0.0.1:8265 --runtime-env-json="${RUNTIME_ENV_JSON}" -- \
  python3 ${MILES_DIR}/train.py \
  "${MODEL_ARGS[@]}" "${LAYER_ARGS[@]}" \
  --primus-config ${MILES_DIR}/examples/primus/qwen3.5-397B-A17B-bf16-rl.yaml --primus-path ${PRIMUS_DIR} \
  --train-backend megatron \
  --hf-checkpoint ${HF_CKPT} "${CKPT_ARGS[@]}" --megatron-to-hf-mode raw \
  --prompt-data $R/data/swe/r2e_easy_val32_miles.jsonl --input-key prompt \
  --load-debug-rollout-data "${BATCH_DIR}/rollout_{rollout_id}.pt" \
  --num-rollout ${NUM_STEPS} --rollout-batch-size 32 --n-samples-per-prompt 16 --global-batch-size 512 \
  --max-seq-len 65536 \
  --advantage-estimator grpo --kl-coef 0.00 --entropy-coef 0.00 --eps-clip 0.2 --eps-clip-high 0.28 \
  --use-tis \
  --optimizer adam --lr 1.4142135624e-06 --lr-decay-style constant --weight-decay 0.0 \
  --adam-beta1 0.9 --adam-beta2 0.999 --clip-grad 0.08838834765 \
  "${OPT_ARGS[@]}" --no-save-optim --no-load-optim \
  --tensor-model-parallel-size $TP "${PP_ARGS[@]}" \
  --context-parallel-size $CP --qkv-format thd \
  --use-dynamic-batch-size --max-tokens-per-gpu ${MAX_TOKENS_PER_GPU} \
  --primus-override seq_length=$(( MAX_TOKENS_PER_GPU * CP )) finetune=false ${PRIMUS_EXTRA:-} \
  --expert-model-parallel-size $EP --expert-tensor-parallel-size $ETP \
  --linear-attention-backend fla \
  "${RC_ARGS[@]}" \
  --micro-batch-size 1 ${GAF_ARGS} \
  --attention-dropout 0.0 --hidden-dropout 0.0 \
  "${GRAD_ARGS[@]}" --attention-softmax-in-fp32 --calculate-per-token-loss \
  --distributed-timeout-minutes 60 \
  --actor-num-nodes ${NODES} --actor-num-gpus-per-node 8 --num-gpus-per-node 8 \
  --train-env-vars "${TRAIN_ENV_VARS}" \
  "$@"
