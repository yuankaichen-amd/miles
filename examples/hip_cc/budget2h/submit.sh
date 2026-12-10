#!/bin/bash
# GLM-5.3-Flash base on 16 AKA 1.0.0 FlyDSL task/sample pairs (pairs.jsonl) with a 7,200 s episode budget, to pair
# against the same pairs of the 3,600 s base eval (rl-main/aka-1.0.0-eval/submit-base.sh). Every setting is that
# eval's except the ones tied to the budget:
#   CC_WALL_S 3600 -> 7200: the episode clock, the prompt's "N minutes of wall clock", the gateway's
#     "[harness] XmYYs of Nm used" reminders and its 25%-elapsed nudge, the container's `timeout` in run.sh and
#     the runner's done-wait backstop all derive from it.
#   CC_BASH_TIMEOUT_MS 1,800,000 -> 3,600,000 (half the budget, as before).
# Kept: CC_FINAL_AT_S_LEFT 180 (the final submit round is a fixed window for one last check, not a share of the
# budget), the 900 s per-check grader timeout, the runner's 90 s wall grace, and the final-grade limits of
# 36feeee92d (GRADE_ATTEMPT_S 60 min, GRADE_DEADLINE_S 120 min).
# TIME_RESUME=1: AKA budget_mode "time" (cc_runner EpisodeSpec.time_resume): an early session end with at least
# 600 s of the 7,200 s left resumes the same Claude Code session with AKA's continuation prompt, at most 20
# sessions, all within the one deadline fixed when the first session starts; the first prompt gets AKA's "may be
# resumed" sentence. Default arm base2h-resume. PROMPT_SUFFIX (no commas) is appended to the first prompt (smoke).
# Grading is the same in every arm: the kernel in solution/ when the episode ends (CC_REWARD_KERNEL=last); the
# best checked kernel is graded for the log only.
# One node serves one arm (ARM_A = ARM_B); CONC (default 4) episodes at a time through the concurrency file.
# A 4 h chunk starts no episode in its last CC_START_RESERVE_S (default 10,200 s: 7,200 + 180 final + 90 grace +
# grading), so each chunk runs one wave and ends between episodes; chunks resume (CC_RESUME=1).
#   submit.sh [extra sbatch args]     e.g. --dependency=afterany:<job>
set -euo pipefail
G=/shared_inference/yuankach/glm53
T=${G}/datasets/flydsl/evals/aka-1.0.0
D=$(dirname "$(readlink -f "$0")")
V3=${G}/hip-cc/rl-main/aka-v3-baseline
OUT=${OUT:-${G}/hip-cc/phase0/aka-1.0.0-eval/base-2h}
TIME_RESUME=${TIME_RESUME:-0}
if [ "${TIME_RESUME}" = 1 ]; then ARM=${ARM:-base2h-resume}; else ARM=${ARM:-base2h}; fi
case "${PROMPT_SUFFIX:-}" in *,*) echo "PROMPT_SUFFIX must not contain commas (sbatch --export)"; exit 1;; esac
HC=$(dirname "${D}")
SA=${G}/models/GLM-5.3-Flash-bf16 MA=/mnt/m2m_nobackup/yuankach/GLM-5.3-Flash-bf16
TOKEN=${GRADER_TOKEN_FILE:-/home/yuankach/.hip_cc/aka_flydsl_eval_token}
PAIRS=${PAIRS:-${D}/pairs.jsonl}
[ -s "${V3}/grader-url.txt" ] && [ -s "${TOKEN}" ] || { echo "need ${V3}/grader-url.txt and ${TOKEN}"; exit 1; }
[ -s "${SA}/model.safetensors.index.json" ] || { echo "${SA} not ready"; exit 1; }
mkdir -p "${OUT}/${ARM}"
[ -s "${OUT}/${ARM}/concurrency" ] || echo "${CONC:-4}" > "${OUT}/${ARM}/concurrency"
E="ALL,HC=${HC},CC_MILES_DIR=$(dirname "$(dirname "${HC}")")"
E+=",HIP_SF_URL_FILE=${V3}/grader-url.txt,HIP_SANDBOX_TOKEN_FILE=${TOKEN},CC_TARGET_LANGUAGE=flydsl"
E+=",CC_PROMPT_TOK_S=50,CC_CONTAINERS_PER_NODE=${CONTAINERS:-16},CC_WALL_S=${WALL_S:-7200},CC_MAX_CALLS=-1,CC_MAX_OUT=16384"
E+=",CC_CONTEXT=262144,CC_CHECKS_UNLIMITED=1,CC_CHECKS_COMPILE=-1,CC_CHECKS_CORRECTNESS=-1,CC_CHECKS_PERF=-1"
E+=",CC_TRACK_BEST=1,CC_SAMPLES=4,GRADER_WAIT_S=${GRADER_WAIT_S:-0},CC_BASH_TIMEOUT_MS=${BASH_TIMEOUT_MS:-3600000}"
E+=",CC_GPU_RUN=1,CC_COMPACT_AT=150000,CC_GRADER_MIN_HEALTHY=${MIN_HEALTHY:-8}"
E+=",CC_FINAL_CALLS=6,CC_FINAL_AT_S_LEFT=180,CC_FINAL_RESERVE_TOKENS=8192,CC_FINAL_CHECKS=1,CC_REWARD_KERNEL=last,CC_IMAGE_TAG=1b5620cb8852"
E+=",REEVAL_OUT=${OUT},ARM_A=${ARM},MODEL_SRC_A=${SA},MODEL_A=${MA},ARM_B=${ARM},MODEL_SRC_B=${SA},MODEL_B=${MA}"
E+=",CC_TASKS=${T}/aka-1.0.0.jsonl,CC_PAIRS=${PAIRS},CC_START_RESERVE_S=${START_RESERVE_S:-10200}"
E+=",CC_TIME_RESUME=${TIME_RESUME},CC_PROMPT_SUFFIX=${PROMPT_SUFFIX:-}"
cd "${HC}/scripts"
J=$(sbatch --parsable -N 1 --time="${TIME:-04:00:00}" --job-name="aka100-${ARM}" \
  --exclude='useocpm2m-097-[028,082,084,087,115,135,154,159,164]' --export="${E}" "$@" run_glm53_hip_cc_reeval.sbatch)
echo "$(date -u +%FT%TZ) aka100-${ARM} ${J} out ${OUT}/${ARM} wall ${WALL_S:-7200} conc $(cat "${OUT}/${ARM}/concurrency") $*" \
  | tee -a "${OUT}/submitted.txt"
