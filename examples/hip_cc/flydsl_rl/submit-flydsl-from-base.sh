#!/bin/bash
# The FlyDSL RL run from GLM-5.3-Flash base (flydsl-rl-from-base.plan.md), on submit-flydsl-fast.sh with the decided
# settings pinned as FLYDSL_* so every chained chunk keeps them:
#   16 trainer (PP 8 x CP 8 x DP 2) + 16 rollout MI300X nodes in one 4-hour job, no smaller fallback (Y-6);
#   pool-v2 (30% family cap, AKA HEAD decontamination, roofline labels; Y-8), as train-mix.jsonl: 60% from-scratch,
#   25% optimize and 15% repair seeds;
#   hybrid roofline reward on the best re-graded kernel, x 0.5 for a wrong final kernel, uncapped (Y-1);
#   serial weight sync (pipelined sync off); durable carry-over, overlapped startup, warm-up, prefetch, predictive
#   save and Triton write-back on;
#   cap continuation as a harness note (FLY-80 in-place mode left out: it breaks the R3 routed-expert rows; Dec 31);
#   fixed 3,600 s clock (no ratchet) and no call bonus (plan D).
# Graders: the 8 Crusoe MI355 hold nodes behind the relay in aka-v3-baseline/grader-url.txt.
#
#   FLYDSL_SMOKE=1 bash submit-flydsl-from-base.sh    # smoke: glm53-flydsl-fb-smoke, full config, 5 steps, no chaining
#   bash submit-flydsl-from-base.sh                   # full run: glm53-flydsl-fb, 300 steps, chained chunks
# Neither is approved yet; this script only submits when run.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
D=/shared_inference/yuankach/glm53/hip-cc/rl-main/flydsl-base
if [ "${FLYDSL_SMOKE:-0}" = 1 ]; then
  # The plan's smoke (H): the production config (3,600 s clock, 12 groups, 128 in flight) for 5 steps, a save at
  # step 3 and at step 5, eval at step 5, no chained chunk. The forced requeue during step 4 is an
  # `scontrol requeue` of this job; the requeued attempt resumes from the step-3 save under the same job id.
  unset FLYDSL_SMOKE
  export FLYDSL_RUN_NAME=${FLYDSL_RUN_NAME:-glm53-flydsl-fb-smoke} FLYDSL_VAL=${FLYDSL_VAL:-${D}/pool-v2/smoke-val.jsonl}
  export MAIN_STEPS=5 FLYDSL_SAVE_INTERVAL=3 FLYDSL_EVAL_INTERVAL=5
  mkdir -p "/shared_inference/yuankach/glm53/ckpt/${FLYDSL_RUN_NAME}"
  touch "/shared_inference/yuankach/glm53/ckpt/${FLYDSL_RUN_NAME}/NO_RESUBMIT"
else
  export FLYDSL_RUN_NAME=${FLYDSL_RUN_NAME:-glm53-flydsl-fb} FLYDSL_VAL=${FLYDSL_VAL:-${D}/pool-v2/val.jsonl}
fi
export FLYDSL_FAST_PROD=1 FLYDSL_MILES_DIR=${FLYDSL_MILES_DIR:-$(cd "${HERE}/../../.." && pwd)}
export FLYDSL_TRAIN=${FLYDSL_TRAIN:-${D}/pool-v2/train-mix.jsonl}
export FLYDSL_TRAINER_NODES=${FLYDSL_TRAINER_NODES:-16} FLYDSL_ROLLOUT_BASE=${FLYDSL_ROLLOUT_BASE:-16} FLYDSL_ROLLOUT_TRY=""
export FLYDSL_REWARD=hybrid FLYDSL_REWARD_KERNEL=best_of
export FLYDSL_FAST_PIPELINE=0 FLYDSL_FAST_DURABLE=1
export FLYDSL_CAP_CONTINUE=${FLYDSL_CAP_CONTINUE:-note}
export FLYDSL_CLOCK_TMIN=3600 FLYDSL_BONUS_LAMBDA=0
[ -e "/shared_inference/yuankach/glm53/ckpt/${FLYDSL_RUN_NAME}/latest_checkpointed_iteration.txt" ] && [ -z "${CC_AFTER:-}" ] &&
  [ "${FLYDSL_ALLOW_RESUME:-0}" != 1 ] && { echo "${FLYDSL_RUN_NAME} already has a checkpoint; set FLYDSL_ALLOW_RESUME=1 to resume it"; exit 1; }
exec bash "${HERE}/submit-flydsl-fast.sh"
