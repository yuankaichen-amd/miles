#!/bin/bash
# FlyDSL RL for Qwen3.8-27B: the GLM-5.3 FlyDSL base recipe (submit-flydsl-base.sh) with the model swapped.
# Same tasks (split/{train,val}.jsonl), agent, Crusoe grader pool, reward, clock schedule, final submit round,
# 128K hard stop and online group filter. Model side: run-qwen3.8-27B-hip-cc-rl.sh (Miles' Qwen3.5 spec through
# Primus, --ref-load torch_dist, raw weight export).
#   trainer   QWEN_TRAIN_NODES (4): TP1 x PP4 x CP8 at data parallel 1, 16K tokens per GPU (128K packed)
#   rollout   QWEN_ROLLOUT_NODES (8): four TP2 SGLang engines per node
# Graders are shared with the GLM runs: in-flight episodes start at QWEN_CONC_START (48) with floor
# QWEN_CONC_FLOOR (32), against GLM's 192 / 64.
# 4-hour chunks chained through CC_RESUBMIT (this script, with CC_AFTER). Real runs need QWEN_APPROVED=1, which is
# set only after the run plan is approved.
# Smoke (QWEN_SMOKE=1, 2 + 1 nodes): run qwen38-flydsl-smoke-<ts>, 2 steps of 1 prompt x 4 on the training split,
# 900 s clock, 4 in-flight episodes, no eval, no save, no resubmit, QWEN_TIME_LIMIT (1:20) so it can backfill.
# QWEN_TEST_ONLY=1 prints Slurm's start estimate (sbatch --test-only) without submitting.
set -euo pipefail
if [ -n "${SLURM_JOB_ID:-}" ] && [ -z "${CC_CLEAN_ENV:-}" ]; then
  keep=(HOME="${HOME}" USER="${USER}" PATH=/usr/local/bin:/usr/bin:/bin CC_CLEAN_ENV=1 CC_AFTER="${CC_AFTER:-}"
    CC_IN_JOB="${SLURM_JOB_ID}")
  for v in $(compgen -v | grep -E '^(QWEN_|FLYDSL_|MAIN_)' || true); do keep+=("${v}=${!v}"); done
  exec env -i "${keep[@]}" bash "$0"
fi
unset CC_CLEAN_ENV CC_CHUNK_GROUP
G=/shared_inference/yuankach/glm53
QW=/shared_inference/yuankach/qwen38-rl
R=${G}/hip-cc/rl-main
D=${R}/flydsl-base
source "${R}/common.env"
export CC_MILES_DIR=${QWEN_MILES_DIR:-/home/yuankach/hip-cc/miles-qwen38}
export HC=${CC_MILES_DIR}/examples/hip_cc
SBATCH_SCRIPT=${HC}/scripts/run_glm53_hip_cc_rl.sbatch
export RUN_SCRIPT=run-qwen3.8-27B-hip-cc-rl.sh
export NODE_PREP=${CC_MILES_DIR}/examples/primus/qwen3.8/patch_fla_cp_autotune.sh
SMOKE=${QWEN_SMOKE:-0}
if [ "${SMOKE}" != 1 ] && [ "${QWEN_APPROVED:-0}" != 1 ]; then
  echo "real Qwen3.8 FlyDSL runs need an approved plan (QWEN_APPROVED=1); use QWEN_SMOKE=1 for a smoke test" >&2
  exit 1
fi
if [ "${SMOKE}" = 1 ]; then
  export RUN_NAME=${QWEN_RUN_NAME:-qwen38-flydsl-smoke-$(date -u +%m%d%H%M)}
else
  export RUN_NAME=${QWEN_RUN_NAME:-qwen38-flydsl-rl}
fi
CKPT=${G}/ckpt/${RUN_NAME}
export HIP_TRAIN=${FLYDSL_TRAIN:-${D}/split/train.jsonl}
export HIP_VAL=${FLYDSL_VAL:-${D}/split/val.jsonl}
[ -s "${HIP_TRAIN}" ] && [ -s "${HIP_VAL}" ] || { echo "missing ${HIP_TRAIN} or ${HIP_VAL}"; exit 1; }
mkdir -p "${CKPT}"
export EVAL_CONFIG=${CKPT}/eval.yaml
printf 'eval:\n  datasets:\n    - name: flydsl-val\n      path: %s\n      n_samples_per_eval_prompt: %s\n' \
  "${HIP_VAL}" "${QWEN_EVAL_SAMPLES:-4}" > "${EVAL_CONFIG}"
export HF_CHECKPOINT=${QW}/models/Qwen3.8-27B
export REF_LOAD=${QWEN_REF_LOAD:-${QW}/models/Qwen3.8-27B_torch_dist_flydsl}
[ -f "${REF_LOAD}/latest_checkpointed_iteration.txt" ] || { echo "missing torch_dist ${REF_LOAD}"; exit 1; }
export CC_SERVED_MODEL=qwen3.8-27b
export HIP_SF_URL_FILE=${FLYDSL_GRADER_URL_FILE:-${R}/aka-v3-baseline/grader-url.txt}
export HIP_SANDBOX_TOKEN_FILE=${FLYDSL_GRADER_TOKEN_FILE:-/home/yuankach/.hip_cc/aka_flydsl_eval_token}
export CC_TARGET_LANGUAGE=flydsl CC_COUNTERS=0 CC_KB=1 CC_TRACK_BEST=1
export TRAINER_NODES=${QWEN_TRAIN_NODES:-4} ROLLOUT_NODES=${QWEN_ROLLOUT_NODES:-8} ROLLOUT_TP=${QWEN_ROLLOUT_TP:-2}
export CC_CONTAINERS_ROLLOUT=32 CC_CONTAINERS_TRAINER=8
export CP_SIZE=8 MAX_TOKENS_PER_GPU=16384 ROLLOUT_MAX_PROMPT_LEN=32768 ROLLOUT_MAX_RESPONSE_LEN=131072
export CC_CONTEXT=131072 CC_COMPACT_AT=0 CC_MAX_OUT=16384 CC_STOP_MARGIN=4096
export MILES_CLEAR_MEMORY_PER_PHASE=1 MILES_CUDA_MEMORY_FRACTION=0.75 MILES_MEMORY_AFTER_FIRST_BACKWARD=1
export SGLANG_MEM_FRACTION=0.8 MILES_WEIGHT_UPDATE_GATHER_PP=1
export MILES_EXTRA_ARGS="--sglang-watchdog-timeout 1200"
EXCLUDE="${EXCLUDE},useocpm2m-097-070,useocpm2m-097-008"
EXCLUDE=$(comm -12 <(tr , '\n' <<< "${EXCLUDE}" | sort -u) <(sinfo -h -N -o %N | sort -u) | paste -sd,)
export CC_MAX_CALLS=200 CC_WALL_S=3600 CC_CHECKS_UNLIMITED=1 CC_CHECKS_COMPILE=-1 CC_CHECKS_CORRECTNESS=-1 CC_CHECKS_PERF=-1
export CC_GPU_RUN=1 CC_FINAL_CALLS=6 CC_FINAL_AT_S_LEFT=180 CC_FINAL_CHECKS=1
export CC_REWARD=log CC_REWARD_KERNEL=last CC_SCHEDULE_FILE=${CKPT}/schedule.json CC_STEP_LOG=${CKPT}/steps.jsonl
export CC_CONC_GATE=1 CC_CONC_LOG=${CKPT}/concurrency.jsonl CC_VAL_SET=flydsl-val
export CC_CONC_START=${QWEN_CONC_START:-48} CC_CONC_FLOOR=${QWEN_CONC_FLOOR:-32}
export CC_HEALTHY_FLOOR=16 CC_GROUP_MIN_STD=0.05
export ROLLOUT_BATCH_SIZE=${QWEN_BATCH:-12} ASYNC_MAX_CONCURRENT_SAMPLES=${QWEN_CONC:-96} NUM_ROLLOUT=${QWEN_STEPS:-300}
export SAVE_INTERVAL=10 EVAL_INTERVAL=10
export TIME_LIMIT_MIN=240 SAVE_MARGIN_MIN=${QWEN_SAVE_MARGIN:-50}
export CC_RESUBMIT=${HC}/flydsl_rl/submit-flydsl-qwen38.sh
TIME_LIMIT=04:00:00
if [ "${SMOKE}" = 1 ]; then
  # One group of 4 at <= 4 in-flight episodes (one grading wave per step); the group filter is off so a
  # zero-variance group cannot stall the step. The short time limit lets the smoke backfill.
  export TRAINER_NODES=${QWEN_TRAIN_NODES:-2} ROLLOUT_NODES=${QWEN_ROLLOUT_NODES:-1}
  export CC_CLOCK_T0=${QWEN_SMOKE_CLOCK:-900} CC_CLOCK_TMIN=${QWEN_SMOKE_CLOCK:-900} CC_WALL_S=${QWEN_SMOKE_CLOCK:-900}
  export ROLLOUT_BATCH_SIZE=1 N_SAMPLES_PER_PROMPT=4 ASYNC_MAX_CONCURRENT_SAMPLES=4 CC_CONC_START=4 CC_CONC_FLOOR=4
  export CC_HEALTHY_FLOOR=1 CC_GROUP_MIN_STD=-1 CC_CONTAINERS_ROLLOUT=4 CC_CONTAINERS_TRAINER=4
  export NUM_ROLLOUT=${QWEN_STEPS:-2} SAVE_INTERVAL=1000000 EVAL_INTERVAL=1000000
  export CC_RESUBMIT=""
  TIME_LIMIT=${QWEN_TIME_LIMIT:-01:20:00}
  export TIME_LIMIT_MIN=$(( 10#${TIME_LIMIT%%:*} * 60 + 10#$(cut -d: -f2 <<< "${TIME_LIMIT}") )) SAVE_MARGIN_MIN=0
fi
SBATCH_TEST=()
[ "${QWEN_TEST_ONLY:-0}" = 1 ] && SBATCH_TEST=(--test-only)
DEP=()
[ -n "${CC_AFTER:-}" ] && DEP=(--dependency="afterany:${CC_AFTER}")
NODES=$(( TRAINER_NODES + ROLLOUT_NODES ))
if [ ${#SBATCH_TEST[@]} -gt 0 ]; then
  sbatch --test-only -N "${NODES}" --time="${TIME_LIMIT}" --job-name="${RUN_NAME}" --exclude="${EXCLUDE}" "${DEP[@]}" \
    --export=ALL "${SBATCH_SCRIPT}"
  exit 0
fi
jid=$(sbatch --parsable -N "${NODES}" --time="${TIME_LIMIT}" --job-name="${RUN_NAME}" --exclude="${EXCLUDE}" "${DEP[@]}" \
  --export=ALL "${SBATCH_SCRIPT}")
echo "$(date -u +%FT%TZ) submitted ${jid} after=${CC_AFTER:-none} run=${RUN_NAME} nodes=${TRAINER_NODES}+${ROLLOUT_NODES} conc=${ASYNC_MAX_CONCURRENT_SAMPLES}/${CC_CONC_START}" >> "${QW}/chunks.log"
echo "${jid}"
