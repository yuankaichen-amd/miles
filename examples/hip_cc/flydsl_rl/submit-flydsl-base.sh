#!/bin/bash
# FlyDSL RL from GLM-5.3-Flash base (flydsl-rl-from-base-plan.md): 16 trainer + 8 rollout nodes (20 = 12 + 8 when 24
# cannot start within FLYDSL_WAIT_MIN), pure RL, KL off,
# 128K hard stop with no compaction, final submit round, last-kernel B.3 log reward, ratcheted clock from 3,600 s,
# gated call bonus, grader concurrency controller (start 96, floor 64), training-pool validation split every 10 steps.
# 4-hour chunks chained through CC_RESUBMIT (this script, with CC_AFTER), as submit-main.sh does. Its own RUN_NAME
# and checkpoint dir, so the HIP run's NO_RESUBMIT marker is not touched.
# No phase-0 sweep: split/{train,val}.jsonl (make_split.py) carry S_task from the roofline cap; groups whose reward
# std is <= 0.05 are dropped online (CC_GROUP_MIN_STD) and the batch refilled.
# Smoke (FLYDSL_SMOKE=1, 12 + 8 nodes): run glm53-flydsl-smoke, 5 steps of 4 prompts x 8 on the training split with
# a 1,800 s clock, validation (16 tasks x 2) and a checkpoint save at step 5, one chunk, no resubmit. It exercises
# 128K training memory, the final round, the reward, the schedule and concurrency logs, eval and save.
set -euo pipefail
if [ -n "${SLURM_JOB_ID:-}" ] && [ -z "${CC_CLEAN_ENV:-}" ]; then
  keep=(HOME="${HOME}" USER="${USER}" PATH=/usr/local/bin:/usr/bin:/bin CC_CLEAN_ENV=1 CC_AFTER="${CC_AFTER:-}"
    CC_IN_JOB="${SLURM_JOB_ID}")
  for v in $(compgen -v | grep -E '^(FLYDSL_|MAIN_)' || true); do keep+=("${v}=${!v}"); done
  exec env -i "${keep[@]}" bash "$0"
fi
# sbatch --export=ALL would hand these to the next chunk, which must not skip the clean env or join this chunk's group.
CC_IN_JOB=${CC_IN_JOB:-${SLURM_JOB_ID:-}}
unset CC_CLEAN_ENV CC_CHUNK_GROUP
G=/shared_inference/yuankach/glm53
R=${G}/hip-cc/rl-main
D=${R}/flydsl-base
source "${R}/common.env"
export HC=/home/yuankach/hip-cc/miles-flydsl-cc/examples/hip_cc CC_MILES_DIR=/home/yuankach/hip-cc/miles-flydsl-cc
SBATCH_SCRIPT=${HC}/scripts/run_glm53_hip_cc_rl.sbatch
SMOKE=${FLYDSL_SMOKE:-0}
if [ "${SMOKE}" = 1 ]; then
  export RUN_NAME=${FLYDSL_RUN_NAME:-glm53-flydsl-smoke}
  FLYDSL_VAL=${FLYDSL_VAL:-${D}/smoke-val.jsonl}
  EVAL_SAMPLES=2
else
  export RUN_NAME=${FLYDSL_RUN_NAME:-glm53-flydsl-rl-base}
  EVAL_SAMPLES=4
fi
CKPT=${G}/ckpt/${RUN_NAME}
export HIP_TRAIN=${FLYDSL_TRAIN:-${D}/split/train.jsonl}
export HIP_VAL=${FLYDSL_VAL:-${D}/split/val.jsonl}
[ -s "${HIP_TRAIN}" ] && [ -s "${HIP_VAL}" ] || { echo "missing ${HIP_TRAIN} or ${HIP_VAL}"; exit 1; }
export EVAL_CONFIG=${D}/eval-${RUN_NAME}.yaml
printf 'eval:\n  datasets:\n    - name: flydsl-val\n      path: %s\n      n_samples_per_eval_prompt: %s\n' \
  "${HIP_VAL}" "${EVAL_SAMPLES}" > "${EVAL_CONFIG}"
export HF_CHECKPOINT=${G}/models/GLM-5.3-Flash-bf16
export HIP_SF_URL_FILE=${FLYDSL_GRADER_URL_FILE:-${R}/aka-v3-baseline/grader-url.txt}
export HIP_SANDBOX_TOKEN_FILE=${FLYDSL_GRADER_TOKEN_FILE:-/home/yuankach/.hip_cc/aka_flydsl_eval_token}
export CC_TARGET_LANGUAGE=flydsl CC_COUNTERS=0 CC_KB=1 CC_TRACK_BEST=1
export TRAINER_NODES=12 ROLLOUT_NODES=8 CC_CONTAINERS_ROLLOUT=32 CC_CONTAINERS_TRAINER=8
export CP_SIZE=8 MAX_TOKENS_PER_GPU=16384 ROLLOUT_MAX_PROMPT_LEN=32768 ROLLOUT_MAX_RESPONSE_LEN=131072
export CC_CONTEXT=131072 CC_COMPACT_AT=0 CC_MAX_OUT=16384 CC_STOP_MARGIN=4096
export MILES_CLEAR_MEMORY_PER_PHASE=1 MILES_CUDA_MEMORY_FRACTION=0.68 PRIMUS_DSA_BWD_R_CHUNK=64 MILES_MEMORY_AFTER_FIRST_BACKWARD=1
export SGLANG_MEM_FRACTION=0.7 ROLLOUT_NCCL_MAX_P2P_NCHANNELS=16 MILES_WEIGHT_UPDATE_GATHER_PP=1
unset TRAIN_HSA_NO_SCRATCH_RECLAIM
export MILES_EXTRA_ARGS="--sglang-watchdog-timeout 1200"
export MILES_WEIGHT_UPDATE_BUCKET_TIMING=1
EXCLUDE="${EXCLUDE},useocpm2m-097-070,useocpm2m-097-008"
EXCLUDE=$(comm -12 <(tr , '\n' <<< "${EXCLUDE}" | sort -u) <(sinfo -h -N -o %N | sort -u) | paste -sd,)  # sbatch rejects unknown nodes
# Plan B.4 / B.8: the clock (CC_WALL_S) comes from the schedule file; CC_MAX_CALLS is only the hang guard.
export CC_MAX_CALLS=200 CC_WALL_S=3600 CC_CHECKS_UNLIMITED=1 CC_CHECKS_COMPILE=-1 CC_CHECKS_CORRECTNESS=-1 CC_CHECKS_PERF=-1
export CC_GPU_RUN=1 CC_FINAL_CALLS=6 CC_FINAL_AT_S_LEFT=180 CC_FINAL_CHECKS=1
export CC_REWARD=log CC_REWARD_KERNEL=last CC_SCHEDULE_FILE=${CKPT}/schedule.json CC_STEP_LOG=${CKPT}/steps.jsonl
export CC_CONC_GATE=1 CC_CONC_LOG=${CKPT}/concurrency.jsonl CC_VAL_SET=flydsl-val
export CC_HEALTHY_FLOOR=16 CC_GROUP_MIN_STD=0.05
export ROLLOUT_BATCH_SIZE=${MAIN_BATCH:-12} ASYNC_MAX_CONCURRENT_SAMPLES=${MAIN_CONC:-128} NUM_ROLLOUT=${MAIN_STEPS:-300}
export SAVE_INTERVAL=10 EVAL_INTERVAL=10
export TIME_LIMIT_MIN=240 SAVE_MARGIN_MIN=${MAIN_SAVE_MARGIN:-90}
export CC_RESUBMIT=${D}/submit-flydsl-base.sh
if [ "${SMOKE}" = 1 ]; then
  export CC_CLOCK_T0=1800 CC_CLOCK_TMIN=1800 CC_WALL_S=1800
  export ROLLOUT_BATCH_SIZE=4 ASYNC_MAX_CONCURRENT_SAMPLES=32 NUM_ROLLOUT=5 SAVE_INTERVAL=5 EVAL_INTERVAL=5
  export CC_RESUBMIT=""
fi
DEP=()
[ -n "${CC_AFTER:-}" ] && DEP=(--dependency="afterany:${CC_AFTER}")
WAIT_S=$(( ${FLYDSL_WAIT_MIN:-30} * 60 ))
# Slurm's start estimate for N nodes, in epoch seconds; empty when it gives none.
est_start() {
  local e
  e=$(sbatch --test-only -N "$1" --time=04:00:00 --exclude="${EXCLUDE}" --export=NONE "${SBATCH_SCRIPT}" 2>&1 |
    sed -n 's/.* to start at \([0-9T:-]*\) .*/\1/p' | head -1)
  [ -n "${e}" ] && date -d "${e}" +%s
}
# One TP8 engine per rollout node: in-flight episodes and the grader gate's starting cap scale with the engines.
rollout_env() { echo "ROLLOUT_NODES=$1 ASYNC_MAX_CONCURRENT_SAMPLES=$(( ${MAIN_CONC:-128} * $1 / 8 )) CC_CONC_START=$(( 96 * $1 / 8 ))"; }
GROUP=""
if [ "${SMOKE}" != 1 ]; then
  # 24 nodes (16 trainer: PP 8 x CP 8 x DP 2) when slurm expects to start them within FLYDSL_WAIT_MIN of when this
  # chunk could start (now, or the end of CC_AFTER), else 20 (12 trainer: PP 12 x CP 8).
  ready=$(date +%s)
  own=0
  if [ -n "${CC_AFTER:-}" ]; then
    e=$(squeue -h -j "${CC_AFTER}" -o %e 2>/dev/null | head -1)
    [ -n "${e}" ] && [ "${e}" != N/A ] && ready=$(date -d "${e}" +%s 2>/dev/null || echo "${ready}")
    own=$(squeue -h -j "${CC_AFTER}" -o %D 2>/dev/null | head -1)
  fi
  TRAINER_NODES=12
  est=$(est_start 24 || true)
  if [ -n "${est}" ] && [ "${est}" -le $(( ready + WAIT_S )) ]; then
    TRAINER_NODES=16
  fi
  export TRAINER_NODES
  # Scale-out: 16 + 16 or 16 + 12 when the extra nodes are idle now with FLYDSL_IDLE_RESERVE idle nodes left for
  # others, and slurm expects the larger chunk to start within FLYDSL_WAIT_MIN. A 16 + 8 sibling queued with it
  # (--begin FLYDSL_WAIT_MIN later) runs instead if the larger one has not started by then; see CC_CHUNK_GROUP.
  if [ "${TRAINER_NODES}" = 16 ]; then
    idle=$(comm -23 <(sinfo -h -p amd-arad-burst -t idle -N -o %N | sort -u) <(tr , '\n' <<< "${EXCLUDE}" | sort -u) | wc -l)
    for r in ${FLYDSL_ROLLOUT_TRY:-16 12}; do
      n=$(( 16 + r ))
      extra=$(( n - ${own:-0} ))
      [ "${extra}" -lt 0 ] && extra=0
      [ $(( idle - extra )) -ge "${FLYDSL_IDLE_RESERVE:-8}" ] || continue
      e=$(est_start "${n}" || true)
      if [ -n "${e}" ] && [ "${e}" -le $(( ready + WAIT_S )) ]; then
        ROLLOUT_NODES=${r} est=${e}
        break
      fi
    done
  fi
  export $(rollout_env "${ROLLOUT_NODES}")
fi
NODES=$(( TRAINER_NODES + ROLLOUT_NODES ))
mkdir -p "${CKPT}"
if [ "${ROLLOUT_NODES}" -gt 8 ]; then
  GROUP=${CKPT}/chunk-group-after-${CC_AFTER:-none}-$(date +%s)
  export CC_CHUNK_GROUP=${GROUP}
fi
jid=$(sbatch --parsable -N "${NODES}" --time=04:00:00 --job-name="${RUN_NAME#glm53-}" --exclude="${EXCLUDE}" "${DEP[@]}" \
  --export=ALL "${SBATCH_SCRIPT}")
echo "$(date -u +%FT%TZ) submitted ${jid} after=${CC_AFTER:-none} run=${RUN_NAME} nodes=${TRAINER_NODES}+${ROLLOUT_NODES} conc=${ASYNC_MAX_CONCURRENT_SAMPLES}/${CC_CONC_START:-96} est=$([ -n "${est:-}" ] && date -u -d "@${est}" +%FT%TZ || echo n/a)${GROUP:+ idle=${idle} group=${GROUP##*/}}" >> "${D}/chunks.log"
if [ -n "${GROUP}" ]; then
  # The fallback can start only FLYDSL_WAIT_MIN after this chunk could: now when CC_AFTER is the job running this.
  b=${ready}
  [ -n "${CC_AFTER:-}" ] && [ "${CC_IN_JOB:-}" = "${CC_AFTER}" ] && b=$(date +%s)
  bid=$(env $(rollout_env 8) sbatch --parsable -N $(( TRAINER_NODES + 8 )) --time=04:00:00 --job-name="${RUN_NAME#glm53-}" \
    --exclude="${EXCLUDE}" "${DEP[@]}" --begin="$(date -d "@$(( b + WAIT_S ))" +%FT%T)" --export=ALL "${SBATCH_SCRIPT}") || bid=""
  printf '%s\n' "${jid}" ${bid} > "${GROUP}"
  echo "$(date -u +%FT%TZ) submitted ${bid:-FAILED} after=${CC_AFTER:-none} run=${RUN_NAME} nodes=${TRAINER_NODES}+8 fallback for ${jid}, begin=$(date -u -d "@$(( b + WAIT_S ))" +%FT%TZ)" >> "${D}/chunks.log"
fi
echo "${jid}"
