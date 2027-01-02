#!/bin/bash
# Offline flydsl-val eval of one HF checkpoint on Crusoe MI355 (amd-spur-v2, amd-burst-qos), with the in-loop
# eval's settings from submit-flydsl-fast.sh: pool-v2 val.jsonl x 4, CC_REWARD=hybrid best_of, 3,600 s clock,
# 128K context with a hard stop (no compaction), note-mode cap continuation, 200 calls, 16,384 output tokens per
# call, unlimited checks, GPU runs, the final round, KB on, image flydsl-cc-rollout:1b5620cb8852, the 18370 grader
# route. One checkpoint on both arms: node i serves arm a or b, each arm runs half of val.jsonl. Resumes
# (CC_RESUME=1), so a preempted job resubmitted with the same NAME finishes only the missing episodes.
#   NAME=iter-19 MODEL_SRC=<hf dir> submit-flydsl-offline-eval.sh [extra sbatch args]
# SMOKE=1: one node, arm a only, val-smoke.jsonl (4 tasks) x 1 sample, 6 h.
# Score: python3 score_offline_eval.py ${OUT}/{a,b}/episodes.jsonl
set -euo pipefail
: "${NAME:?}" "${MODEL_SRC:?}"
[ "${SMOKE:-0}" = 1 ] && { NODES=1 SAMPLES=1 TIME=${TIME:-06:00:00} TASKS_A=val-smoke.jsonl; }
TASKS_A=${TASKS_A:-val-a.jsonl}
export SHARED_ROOT=${SHARED_ROOT:-/shared_nfs/yuankach/glm53}
HC=${HC:-$(dirname "$(dirname "$(readlink -f "$0")")")}
MILES=$(dirname "$(dirname "${HC}")")
T=${VAL_DIR:-${SHARED_ROOT}/flydsl-eval/pool-v2}
OUT=${OUT:-${SHARED_ROOT}/flydsl-eval/glm53-flydsl-fb/${NAME}}
URL_FILE=${HIP_SF_URL_FILE:-${SHARED_ROOT}/flydsl-eval/grader-url.txt}
TOKEN=${HIP_SANDBOX_TOKEN_FILE:-${HOME}/.hip_cc/aka_flydsl_eval_token}
MODEL_LOCAL=${MODEL_LOCAL:-/mnt/m2m_nobackup/${USER}/models/$(basename "${MODEL_SRC}")}
[ -s "${URL_FILE}" ] && [ -s "${TOKEN}" ] || { echo "need ${URL_FILE} and ${TOKEN}"; exit 1; }
for f in val.jsonl "${TASKS_A}" val-b.jsonl; do [ -s "${T}/${f}" ] || { echo "missing ${T}/${f}"; exit 1; }; done
[ -s "${MODEL_SRC}/model.safetensors.index.json" ] && [ -s "${MODEL_SRC}/chat_template.jinja" ] || { echo "${MODEL_SRC} not ready"; exit 1; }
for arm in a b; do mkdir -p "${OUT}/${arm}"; [ -s "${OUT}/${arm}/concurrency" ] || echo "${CONTAINERS:-16}" > "${OUT}/${arm}/concurrency"; done
E="ALL,HC=${HC},CC_MILES_DIR=${MILES},SHARED_ROOT=${SHARED_ROOT}"
E+=",HIP_SF_URL_FILE=${URL_FILE},HIP_SANDBOX_TOKEN_FILE=${TOKEN},CC_TARGET_LANGUAGE=flydsl,CC_IMAGE_TAG=1b5620cb8852"
E+=",CC_CONTAINERS_PER_NODE=${CONTAINERS:-16},CC_WALL_S=3600,CC_MAX_CALLS=200,CC_MAX_OUT=16384,CC_STOP_MARGIN=4096"
E+=",CC_CONTEXT=131072,CC_COMPACT_AT=0,CC_CAP_CONTINUE_MODE=note,CC_KB=1,CC_GPU_RUN=1,CC_TRACK_BEST=1"
E+=",CC_CHECKS_UNLIMITED=1,CC_CHECKS_COMPILE=-1,CC_CHECKS_CORRECTNESS=-1,CC_CHECKS_PERF=-1,CC_BASH_TIMEOUT_MS=1800000"
E+=",CC_FINAL_CALLS=6,CC_FINAL_AT_S_LEFT=180,CC_FINAL_CHECKS=1,CC_REWARD=hybrid,CC_REWARD_KERNEL=best_of"
E+=",CC_SAMPLES=${SAMPLES:-4},GRADER_WAIT_S=${GRADER_WAIT_S:-0}"
E+=",REEVAL_OUT=${OUT},ARM_A=a,MODEL_SRC_A=${MODEL_SRC},MODEL_A=${MODEL_LOCAL},ARM_B=b,MODEL_SRC_B=${MODEL_SRC},MODEL_B=${MODEL_LOCAL}"
E+=",CC_TASKS=${T}/val.jsonl,CC_TASKS_A=${T}/${TASKS_A},CC_TASKS_B=${T}/val-b.jsonl"
cd "${HC}/scripts"
# Spur's sbatch rejects --nice.
S="${OUT}/run_glm53_hip_cc_reeval.sbatch"
grep -v '^#SBATCH --nice' run_glm53_hip_cc_reeval.sbatch > "${S}"
J=$(sbatch --parsable -N "${NODES:-4}" --time="${TIME:-24:00:00}" --job-name="flydsl-eval-${NAME}" \
  --account=amd-primus-cicd --partition=amd-spur-v2 --qos=amd-burst-qos --gres=gpu:8 \
  --output="${SHARED_ROOT}/logs/hip-cc-reeval-%j.out" --export="${E}" "$@" "${S}")
echo "$(date -u +%FT%TZ) flydsl-eval ${NAME} ${J} nodes ${NODES:-4} model ${MODEL_SRC} out ${OUT} $*" | tee -a "${OUT}/../submitted.txt"
