#!/bin/bash
# Qwen3.8-27B base on the AKA 1.0.0 FlyDSL tasks (62 tasks x SAMPLES, task_version 755f8e174dd8), with the agent
# settings of the GLM-5.3-Flash base eval (rl-main/aka-1.0.0-eval/submit-base.sh): image flydsl-cc-rollout:1b5620cb8852,
# 3,600 s, 256K context, compaction at ~150K, 16,384 output tokens per call, no call or check caps, Bash cap
# 1,800,000 ms, final submit round, last-kernel reward with best tracking. This checkout's hip_cc_agent.py carries
# the 60 min / 120 min final-grade timeouts.
# Serving: SGLANG_URL (an external endpoint, e.g. SGLang on a Crusoe MI355 node) serves both arms; without it each
# arm's nodes run a local SGLang TP8 engine (MI300X).
#   OUT=<dir> [SGLANG_URL=http://ip:port] [TASKS_A=.. TASKS_B=..] [NODES=4] [SAMPLES=4] submit_aka100_qwen38_base.sh [sbatch args]
set -euo pipefail
G=/shared_inference/yuankach/glm53
T=${G}/datasets/flydsl/evals/aka-1.0.0
D=$(dirname "$(readlink -f "$0")")
HC=$(dirname "${D}")
MILES=$(dirname "$(dirname "${HC}")")
V3=${G}/hip-cc/rl-main/aka-v3-baseline
OUT=${OUT:?set OUT}
TASKS_A=${TASKS_A:-${T}/aka-1.0.0a.jsonl} TASKS_B=${TASKS_B:-${T}/aka-1.0.0b.jsonl}
SA=${MODEL_SRC:-/shared_inference/yuankach/qwen38-rl/models/Qwen3.8-27B} MA=/mnt/m2m_nobackup/yuankach/Qwen3.8-27B
TOKEN=${GRADER_TOKEN_FILE:-/home/yuankach/.hip_cc/aka_flydsl_eval_token}
[ -s "${V3}/grader-url.txt" ] && [ -s "${TOKEN}" ] || { echo "need ${V3}/grader-url.txt and ${TOKEN}"; exit 1; }
[ -s "${TASKS_A}" ] && [ -s "${TASKS_B}" ] || { echo "missing ${TASKS_A} or ${TASKS_B}"; exit 1; }
[ -s "${SA}/model.safetensors.index.json" ] && [ -s "${SA}/chat_template.jinja" ] || { echo "${SA} not ready"; exit 1; }
if [ -n "${SGLANG_URL:-}" ]; then
  curl -sf -m 10 "${SGLANG_URL}/health" >/dev/null || { echo "${SGLANG_URL}/health is not answering"; exit 1; }
fi
for arm in a b; do mkdir -p "${OUT}/${arm}"; [ -s "${OUT}/${arm}/concurrency" ] || echo "${CONC:-16}" > "${OUT}/${arm}/concurrency"; done
E="ALL,HC=${HC},CC_MILES_DIR=${MILES}"
E+=",HIP_SF_URL_FILE=${V3}/grader-url.txt,HIP_SANDBOX_TOKEN_FILE=${TOKEN},CC_TARGET_LANGUAGE=flydsl"
E+=",CC_PROMPT_TOK_S=50,CC_CONTAINERS_PER_NODE=${CONTAINERS:-16},CC_WALL_S=3600,CC_MAX_CALLS=-1,CC_MAX_OUT=16384"
E+=",CC_CONTEXT=262144,CC_CHECKS_UNLIMITED=1,CC_CHECKS_COMPILE=-1,CC_CHECKS_CORRECTNESS=-1,CC_CHECKS_PERF=-1"
E+=",CC_TRACK_BEST=1,CC_SAMPLES=${SAMPLES:-4},GRADER_WAIT_S=${GRADER_WAIT_S:-0},CC_BASH_TIMEOUT_MS=1800000"
E+=",CC_GPU_RUN=1,CC_COMPACT_AT=150000,CC_GRADER_MIN_HEALTHY=${MIN_HEALTHY:-8}"
E+=",CC_FINAL_CALLS=6,CC_FINAL_AT_S_LEFT=180,CC_FINAL_RESERVE_TOKENS=8192,CC_FINAL_CHECKS=1,CC_REWARD_KERNEL=last,CC_IMAGE_TAG=1b5620cb8852"
E+=",REEVAL_OUT=${OUT},ARM_A=a,MODEL_SRC_A=${SA},MODEL_A=${MA},ARM_B=b,MODEL_SRC_B=${SA},MODEL_B=${MA}"
E+=",CC_TASKS=${T}/aka-1.0.0.jsonl,CC_TASKS_A=${TASKS_A},CC_TASKS_B=${TASKS_B}"
E+=",CC_SERVED_MODEL=qwen3.8-27b,CC_TITO_MODEL=qwen38small,SGLANG_TP=8"
E+=",CC_CHAT_TEMPLATE_PATH=${MILES}/miles/utils/chat_template_utils/templates/qwen3.8_small_and_flash_next_fixed.jinja"
E+=",SGLANG_URL_A=${SGLANG_URL:-},SGLANG_URL_B=${SGLANG_URL:-}"
cd "${HC}/scripts"
# sbatch --export splits on commas, so the space-separated SGLang flags go through the environment.
export SGLANG_PARSER_ARGS="--reasoning-parser qwen3 --tool-call-parser qwen3_coder"
export SGLANG_EXTRA="--attention-backend triton"
J=$(sbatch --parsable -N "${NODES:-4}" --time="${TIME:-04:00:00}" --job-name="${JOB_NAME:-aka100-qwen38}" \
  --exclude='useocpm2m-097-[028,082,084,087,115,135,154,159,164]' --export="${E}" "$@" run_glm53_hip_cc_reeval.sbatch)
echo "$(date -u +%FT%TZ) ${JOB_NAME:-aka100-qwen38} ${J} out ${OUT} nodes ${NODES:-4} samples ${SAMPLES:-4} url ${SGLANG_URL:-local} $*" \
  | tee -a "${OUT}/submitted.txt"
