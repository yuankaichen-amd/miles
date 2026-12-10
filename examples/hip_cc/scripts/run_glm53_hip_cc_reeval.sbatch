#!/bin/bash
#SBATCH --job-name=glm53-hip-cc-reeval
#SBATCH --account=amd-rccl-guest
#SBATCH --partition=amd-arad-burst
#SBATCH --qos=low
#SBATCH --nice=1000
#SBATCH --no-requeue
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:mi300x:8
#SBATCH --exclusive
#SBATCH --time=04:00:00
#SBATCH --output=/shared_inference/yuankach/glm53/logs/hip-cc-reeval-%j.out
# Paired Phase 0b eval of two checkpoints in one allocation: node i serves arm (i mod 2), so each arm gets
# SLURM_NNODES/2 SGLang TP8 engines, its own session servers and its own cc nodes (CC_CONTAINERS_PER_NODE
# containers each). Both arms' drivers start together on node 0 with the same task/sample order, the same
# budgets and the same grader, at CC_CONTAINERS_PER_NODE sessions per engine. Same stack as
# run_glm53_hip_cc_phase0.sbatch otherwise.
#
#   sbatch -N 8 --exclude=... --export=ALL,REEVAL_OUT=<dir>,ARM_A=base,MODEL_SRC_A=...,MODEL_A=/mnt/...,\
#     ARM_B=iter60,MODEL_SRC_B=...,MODEL_B=/mnt/...,CC_TASKS=...,HIP_SF_URL_FILE=...,HIP_SANDBOX_TOKEN_FILE=... \
#     run_glm53_hip_cc_reeval.sbatch
# Results: $REEVAL_OUT/<arm>/episodes.jsonl (CC_RESUME=1, so a second job finishes what the first left).
# One checkpoint: MODEL_*_B = MODEL_*_A and CC_TASKS_A / CC_TASKS_B halves of the task file.
# CC_TARGET_LANGUAGE=flydsl (AKA v3 FlyDSL tasks): solution/kernel.py, the flydsl-cc-rollout image (LATEST-flydsl)
# and the aka_flydsl grader.
# Other models: CC_TITO_MODEL (session-server tokenizer family, default glm53), SGLANG_PARSER_ARGS, SGLANG_EXTRA and
# SGLANG_TP replace the GLM-5.3 serving flags. CC_CHAT_TEMPLATE_PATH must be the family's FixedTemplate.template
# (miles/utils/chat_template_utils/templates/) when it has one: this config bypasses the --tito-model resolution in
# miles/utils/arguments.py, and glm53 is fine without it only because its fixed template is the native one. SGLANG_URL_A / SGLANG_URL_B serve an arm from an external SGLang
# endpoint (e.g. on Crusoe) instead of a local engine: that arm's nodes skip staging and SGLang and only run the
# session server (backend_url = the endpoint, tokenizer read from MODEL_SRC_*) and the cc containers.
set -euo pipefail
# Exported: cc_node.sh (runner, gateway, prompt) falls back to another worktree when HC is unset.
export HC=${HC:-/home/yuankach/hip-cc/miles-reeval/examples/hip_cc}
SNAP=/shared_inference/yuankach/glm53/logs/hip-cc-reeval-${SLURM_JOB_ID}/scripts
mkdir -p "${SNAP}"
cp /home/yuankach/Miles-Primus/scripts/{env.sh,node_setup.sh,mhc_rocm_patch.py,kpool_triton_patch.py,kpool_indexer_kernels.py} "${SNAP}/"
cp "${HC}/scripts/cc_node.sh" "${HC}/scripts/stage_model.sh" "${SNAP}/"
export SHARED_ROOT=${SHARED_ROOT:-/shared_inference/yuankach/glm53}
# shellcheck disable=SC1091
source "${SNAP}/env.sh"
export MILES_DIR=${CC_MILES_DIR:-/home/yuankach/hip-cc/miles-reeval}

: "${REEVAL_OUT:?}" "${ARM_A:?}" "${ARM_B:?}" "${MODEL_A:?}" "${MODEL_B:?}" "${MODEL_SRC_A:?}" "${MODEL_SRC_B:?}"
SGLANG_URL_A=${SGLANG_URL_A:-} SGLANG_URL_B=${SGLANG_URL_B:-}
[ -n "${SGLANG_URL_A}" ] && MODEL_A=${MODEL_SRC_A}
[ -n "${SGLANG_URL_B}" ] && MODEL_B=${MODEL_SRC_B}
CC_TITO_MODEL=${CC_TITO_MODEL:-glm53}
SGLANG_TP=${SGLANG_TP:-8}
SGLANG_PARSER_ARGS=${SGLANG_PARSER_ARGS:---reasoning-parser glm45 --tool-call-parser glm47}
export CKPT_MODE=nfs ROLLOUT_DUMMY_LOAD=0 SHARED_CKPT=${MODEL_A} HF_CKPT=${MODEL_A}
export CC_STEP=0b
CC_CONTEXT=${CC_CONTEXT:-131072}
NODES=${SLURM_NNODES}
[ $(( NODES % 2 )) = 0 ] || { echo "need an even node count, have ${NODES}"; exit 1; }
export CC_CONTAINERS_PER_NODE=${CC_CONTAINERS_PER_NODE:-16}
ARM_CONCURRENCY=$(( NODES / 2 * CC_CONTAINERS_PER_NODE ))
SGLANG_PORT=${SGLANG_PORT:-30000}
SESSION_PORT=${CC_SESSION_PORT:-30100}
export HIP_SF_URL_FILE=${HIP_SF_URL_FILE:?} HIP_SANDBOX_TOKEN_FILE=${HIP_SANDBOX_TOKEN_FILE:?}
export CC_PROMPT_TOK_S=${CC_PROMPT_TOK_S:-}
export CC_TARGET_LANGUAGE=${CC_TARGET_LANGUAGE:-hip}
if [ "${CC_TARGET_LANGUAGE}" = flydsl ]; then
  export CC_KERNEL_FILE=solution/kernel.py CC_KERNEL_IMPLEMENTED=1 CC_GRADER_EXECUTOR=aka_flydsl
  export CC_IMAGE_REPO=${CC_IMAGE_REPO:-flydsl-cc-rollout} CC_IMAGE_LATEST=${CC_IMAGE_LATEST:-LATEST-flydsl}
  export CC_AKA_V3_ROOT=${CC_AKA_V3_ROOT:-/shared_inference/yuankach/glm53/datasets/flydsl/aka-flydsl-v3-755f8e17}
fi
export CC_BASH_TIMEOUT_MS=${CC_BASH_TIMEOUT_MS:-1800000}
CC_TRACK_BEST=${CC_TRACK_BEST:-0} CC_CHECKS_UNLIMITED=${CC_CHECKS_UNLIMITED:-0}
# CC_GPU_RUN=1: aka-eval run (a command on an MI355X through the grader's /run). CC_COMPACT_AT > 0: Claude Code
# auto-compacts at about that many context tokens instead of the episode ending at the window.
CC_GPU_RUN=${CC_GPU_RUN:-0} CC_COMPACT_AT=${CC_COMPACT_AT:-0}
CC_TASKS=${CC_TASKS:?}
CC_WALL_S=${CC_WALL_S:-2400} CC_MAX_CALLS=${CC_MAX_CALLS:-80} CC_MAX_OUT=${CC_MAX_OUT:-16384}
CC_STOP_MARGIN=${CC_STOP_MARGIN:-4096} CC_SAMPLES=${CC_SAMPLES:-4} CC_TEMPERATURE=${CC_TEMPERATURE:-1.0}
# Per-episode check budgets; a negative value (and CC_MAX_CALLS < 0) means no cap, as in AKA's time-only mode.
CC_CHECKS_COMPILE=${CC_CHECKS_COMPILE:-20} CC_CHECKS_CORRECTNESS=${CC_CHECKS_CORRECTNESS:-10} CC_CHECKS_PERF=${CC_CHECKS_PERF:-4}
# GRADER_WAIT_S > 0: start the model servers without a grader and wait up to that long for the grader after they
# are healthy (the grader nodes are brought up only then); models_ready marks that point in RUN_DIR.
GRADER_WAIT_S=${GRADER_WAIT_S:-0}
RUN_DIR=${SHARED_ROOT}/logs/hip-cc-reeval-${SLURM_JOB_ID}
export CC_RUN_DIR=${RUN_DIR}/cc

mapfile -t ALL_NODES < <(scontrol show hostnames "${SLURM_JOB_NODELIST}")
ROLL_LIST=$(IFS=,; echo "${ALL_NODES[*]}")
host_ip() { srun --overlap -N1 -n1 -w "$1" bash -c "ip -4 -o addr show ${SOCKET_IFNAME} | awk '{print \$4}' | cut -d/ -f1"; }
export HEAD_IP=$(host_ip "${ALL_NODES[0]}")
declare -A ARM_OF MODEL_OF IP_OF EXT_OF BACKEND_OF
ARM_MAP=""
for i in "${!ALL_NODES[@]}"; do
  h=${ALL_NODES[$i]}
  if [ $(( i % 2 )) = 0 ]; then ARM_OF[$h]=${ARM_A}; MODEL_OF[$h]=${MODEL_A}; EXT_OF[$h]=${SGLANG_URL_A}
  else ARM_OF[$h]=${ARM_B}; MODEL_OF[$h]=${MODEL_B}; EXT_OF[$h]=${SGLANG_URL_B}; fi
  IP_OF[$h]=$(host_ip "$h")
  BACKEND_OF[$h]=${EXT_OF[$h]:-http://127.0.0.1:${SGLANG_PORT}}
  ARM_MAP+="${h}=${ARM_OF[$h]} "
done
export ARM_MAP

for src in "${MODEL_SRC_A}" "${MODEL_SRC_B}"; do
  python3 - "${src}/config.json" "${CC_CONTEXT}" <<'EOF'
import json, sys
config = json.load(open(sys.argv[1]))
config = config.get("text_config", config)
limit = config.get("max_position_embeddings", 0)
assert limit >= int(sys.argv[2]), f"{sys.argv[1]}: max_position_embeddings {limit} < CC_CONTEXT {sys.argv[2]}"
print(f"context gate {sys.argv[1]}: max_position_embeddings {limit}, CC_CONTEXT {sys.argv[2]}")
EOF
done

# Each arm may read its own task file (CC_TASKS_A / CC_TASKS_B); both default to CC_TASKS.
CC_TASKS_A=${CC_TASKS_A:-${CC_TASKS}} CC_TASKS_B=${CC_TASKS_B:-${CC_TASKS}}
for tasks in "${CC_TASKS_A}" "${CC_TASKS_B}"; do
  python3 - "${tasks}" <<'EOF'
import json, sys
splits = {json.loads(line)["label"]["split"] for line in open(sys.argv[1]) if line.strip()}
assert splits and splits <= {"t2h-eval128", "aka38-t2h", "aka-v3-flydsl", "aka13-flydsl", "flydsl-train"}, f"{sys.argv[1]} has splits {sorted(splits)}"
print(f"task gate {sys.argv[1]}: splits {sorted(splits)}, {sum(1 for line in open(sys.argv[1]) if line.strip())} tasks")
EOF
done

echo "== reeval job ${SLURM_JOB_ID} on ${SLURM_JOB_NODELIST}: HC=${HC} MILES_DIR=${MILES_DIR} out ${REEVAL_OUT}"
echo "pin $(git -C "${MILES_DIR}" rev-parse --short=10 HEAD)$(git -C "${MILES_DIR}" status --porcelain --untracked-files=no | grep -q . && echo +dirty)"
for h in "${ALL_NODES[@]}"; do
  if [ -n "${EXT_OF[$h]}" ]; then serve="external SGLang ${EXT_OF[$h]}"; else serve="SGLang TP${SGLANG_TP} ${MODEL_OF[$h]##*/}"; fi
  echo "node ${h} ${IP_OF[$h]}: arm ${ARM_OF[$h]}, ${serve}, ${CC_CONTAINERS_PER_NODE} containers"
done
echo "serving: tito ${CC_TITO_MODEL}, parsers ${SGLANG_PARSER_ARGS}"
echo "drivers: ${ARM_A} on ${CC_TASKS_A} and ${ARM_B} on ${CC_TASKS_B}, x ${CC_SAMPLES} samples, concurrency ${ARM_CONCURRENCY} each"
echo "grader: URLs from ${HIP_SF_URL_FILE}; token file ${HIP_SANDBOX_TOKEN_FILE}"
echo "budgets: calls ${CC_MAX_CALLS}, wall ${CC_WALL_S}s, max_out ${CC_MAX_OUT}, margin ${CC_STOP_MARGIN}, context ${CC_CONTEXT}," \
     "temperature ${CC_TEMPERATURE}, prompt tok/s ${CC_PROMPT_TOK_S:-100 (old line)}," \
     "checks compile ${CC_CHECKS_COMPILE} correctness ${CC_CHECKS_CORRECTNESS} performance ${CC_CHECKS_PERF} (negative = no cap)," \
     "unlimited checks ${CC_CHECKS_UNLIMITED}, track best ${CC_TRACK_BEST}, grader wait ${GRADER_WAIT_S}s," \
     "bash timeout ${CC_BASH_TIMEOUT_MS}ms, gpu run ${CC_GPU_RUN}, compact at ${CC_COMPACT_AT}," \
     "final round calls ${CC_FINAL_CALLS:-0} at ${CC_FINAL_AT_S_LEFT:-default}s left, reward ${CC_REWARD:-legacy}" \
     "kernel ${CC_REWARD_KERNEL:-best_of}"
echo "language ${CC_TARGET_LANGUAGE}: kernel ${CC_KERNEL_FILE:-solution/kernel.hip}, image ${CC_IMAGE_REPO:-hip-cc-rollout}" \
     "(${CC_IMAGE_LATEST:-LATEST}), grader executor ${CC_GRADER_EXECUTOR:-aka_hip}"
[ "${DRY_RUN:-0}" = 1 ] && { echo "DRY_RUN: nothing started"; exit 0; }

mkdir -p "${CC_RUN_DIR}" "${REEVAL_OUT}/${ARM_A}" "${REEVAL_OUT}/${ARM_B}"
echo "$(date -u +%FT%TZ) job ${SLURM_JOB_ID} nodes ${SLURM_JOB_NODELIST} map ${ARM_MAP}" >> "${REEVAL_OUT}/runs.log"

srun --nodes="${NODES}" --ntasks="${NODES}" --ntasks-per-node=1 --kill-on-bad-exit=1 bash -c '
  h=$(hostname); arm=""
  for kv in ${ARM_MAP}; do [ "${kv%%=*}" = "$h" ] && arm=${kv#*=}; done
  if [ "$arm" = "'"${ARM_A}"'" ]; then src='"${MODEL_SRC_A}"' dst='"${MODEL_A}"' ext='"${SGLANG_URL_A}"'
  else src='"${MODEL_SRC_B}"' dst='"${MODEL_B}"' ext='"${SGLANG_URL_B}"'; fi
  [ -n "$ext" ] && { echo "$h: arm $arm served by $ext, no staging"; exit 0; }
  bash '"${SNAP}"'/stage_model.sh "$src" "$dst" '"${SHARED_ROOT}"'/hip-cc/p0a/stage-${dst##*/}-$h' \
  || { echo "== stage failed on a node; not starting the stack"; exit 1; }
echo "== weights verified on every node"

: > "${CC_RUN_DIR}/cc_nodes.txt"
export CC_SECRETS_DIR=${HOME}/.hip_cc/run-${SLURM_JOB_ID}
( umask 077; mkdir -p "${CC_SECRETS_DIR}"
  python3 -c "import secrets,sys; [open(f'{sys.argv[1]}/{n}', 'w').write(secrets.token_urlsafe(32)) for n in ('runner_token', 'gateway_admin_token')]" "${CC_SECRETS_DIR}" )

cleanup() {
  trap - EXIT USR1 TERM
  echo "cleanup $(date -u)"
  srun --overlap --nodes="${NODES}" --ntasks-per-node=1 -w "${ROLL_LIST}" bash -c "docker rm -f ${CNAME} cc_gw_${SLURM_JOB_ID} cc_drv_${ARM_A}_${SLURM_JOB_ID} cc_drv_${ARM_B}_${SLURM_JOB_ID} >/dev/null 2>&1; docker ps -aq --filter label=cc.job=${SLURM_JOB_ID} | xargs -r docker rm -f >/dev/null 2>&1; true" || true
  shred -u "${CC_SECRETS_DIR}"/* 2>/dev/null || true
  rmdir "${CC_SECRETS_DIR}" 2>/dev/null || true
}
trap cleanup EXIT
trap 'echo "caught signal"; exit 1' USR1 TERM

if [ "${GRADER_WAIT_S}" -le 0 ]; then
  python3 "${HC}/phase0a/relay_health.py" || { echo "grader health failed; no containers started"; exit 1; }
fi

srun --nodes="${NODES}" --ntasks="${NODES}" --ntasks-per-node=1 --kill-on-bad-exit=1 -w "${ROLL_LIST}" \
  bash "${SNAP}/cc_node.sh" verify || { echo "image verification failed; no containers started"; exit 1; }

srun --overlap --nodes="${NODES}" --ntasks="${NODES}" --ntasks-per-node=1 -w "${ROLL_LIST}" \
  bash "${SNAP}/cc_node.sh" > "${CC_RUN_DIR}/cc_node.log" 2>&1 &
CC_PID=$!

srun --nodes="${NODES}" --ntasks="${NODES}" --ntasks-per-node=1 --kill-on-bad-exit=1 -w "${ROLL_LIST}" \
  bash "${SNAP}/node_setup.sh"

SGLANG_ENV="export SGLANG_USE_AITER=1 HSA_NO_SCRATCH_RECLAIM=1 PYTHONPATH=${SGLANG_DIR:-/home/yuankach/Miles-Primus/sglang-yk/python}:${MILES_DIR}"
SGLANG_ENV+=" AITER_ONLINE_TUNE=0 HIP_FORCE_DEV_KERNARG=1 AITER_CONFIG_FMOE=${AITER_CONFIG_FMOE:-${SHARED_ROOT}/aiter_configs/tuned_fmoe_mi300.csv}"
SGLANG_EXTRA=${SGLANG_EXTRA-"--dsa-prefill-backend tilelang --dsa-decode-backend tilelang --moe-runner-backend aiter --cuda-graph-max-bs-decode 128"}
for h in "${ALL_NODES[@]}"; do
  model=${MODEL_OF[$h]}
  python3 - "${model}" "${SESSION_PORT}" "${BACKEND_OF[$h]}" "${CC_TITO_MODEL}" "${CC_CHAT_TEMPLATE_PATH:-}" \
    > "${RUN_DIR}/session_config-${h}.json" <<'EOF'
import json, sys
model, port, backend, tito, template = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5] or None
print(json.dumps({
    "host": "0.0.0.0", "port": port, "instance_id": None, "backend_url": backend,
    "timeout": None, "hf_checkpoint": model, "chat_template_path": template, "tito_model": tito,
    "apply_chat_template_kwargs": None, "use_rollout_routing_replay": False, "use_rollout_indexer_replay": False,
    "use_sampling_support_replay": False, "sglang_speculative_algorithm": None, "num_layers": None,
    "moe_router_topk": None, "save_debug_trajectory_data": None, "lora_rank": 0, "lora_adapter_path": None,
    "lora_train_only": False, "use_session_server": "v2", "session_message_matcher": "strict",
    "pause_generation_mode": None, "session_sample_picker_path": None, "session_sample_postprocessor_path": None}), end="")
EOF
  launch_sglang="docker exec -d ${CNAME} bash -c '${SGLANG_ENV}; cd ${MILES_DIR}; python3 -m sglang.launch_server --model-path ${model} \
      --tp ${SGLANG_TP} --host 0.0.0.0 --port ${SGLANG_PORT} --trust-remote-code --context-length ${CC_CONTEXT} \
      ${SGLANG_PARSER_ARGS} --max-running-requests ${SGLANG_MAX_RUNNING_REQUESTS:-64} \
      --chunked-prefill-size 16384 --mem-fraction-static 0.8 ${SGLANG_EXTRA} \
      > ${RUN_DIR}/sglang-${h}.log 2>&1'"
  [ -n "${EXT_OF[$h]}" ] && launch_sglang=true
  srun --overlap -N1 -n1 -w "${h}" bash -c "
    ${launch_sglang}
    docker exec -d ${CNAME} bash -c 'export PYTHONPATH=${MILES_DIR} HF_MODULES_CACHE=/tmp/hf_modules; cd ${MILES_DIR}; \
      python3 -m miles.rollout.session.server --config-json \"\$(cat ${RUN_DIR}/session_config-${h}.json)\" \
      > ${RUN_DIR}/session-${h}.log 2>&1'"
done

echo "waiting for SGLang, session servers and cc nodes"
for _ in $(seq 1 360); do
  ready=0
  for h in "${ALL_NODES[@]}"; do
    curl -sf -m 3 "${EXT_OF[$h]:-http://${IP_OF[$h]}:${SGLANG_PORT}}/health" >/dev/null && curl -sf -m 3 "http://${IP_OF[$h]}:${SESSION_PORT}/health" >/dev/null && ready=$(( ready + 1 ))
  done
  nodes_up=$(wc -l < "${CC_RUN_DIR}/cc_nodes.txt")
  [ "${ready}" = "${NODES}" ] && [ "${nodes_up}" = "${NODES}" ] && break
  kill -0 "${CC_PID}" 2>/dev/null || { echo "cc_node step died"; tail -40 "${CC_RUN_DIR}/cc_node.log"; exit 1; }
  sleep 10
done
[ "${ready}" = "${NODES}" ] && [ "${nodes_up}" = "${NODES}" ] || { echo "not ready: sglang+session ${ready}/${NODES}, cc nodes ${nodes_up}/${NODES}"; exit 1; }

declare -A SESS NODEFILE
for arm in "${ARM_A}" "${ARM_B}"; do
  SESS[$arm]=""
  NODEFILE[$arm]=${CC_RUN_DIR}/cc_nodes-${arm}.txt
  : > "${NODEFILE[$arm]}"
done
for h in "${ALL_NODES[@]}"; do
  arm=${ARM_OF[$h]}
  SESS[$arm]+="${SESS[$arm]:+,}http://${IP_OF[$h]}:${SESSION_PORT}"
  cat "${CC_RUN_DIR}/cc_nodes.d/${h}" >> "${NODEFILE[$arm]}"
done
for arm in "${ARM_A}" "${ARM_B}"; do echo "ready ${arm}: sessions ${SESS[$arm]}; cc nodes $(paste -sd' ' "${NODEFILE[$arm]}")"; done

if [ "${GRADER_WAIT_S}" -gt 0 ]; then
  date -u +%FT%TZ > "${RUN_DIR}/models_ready"
  echo "models ready $(date -u); waiting up to ${GRADER_WAIT_S}s for the grader"
  grader_deadline=$(( $(date +%s) + GRADER_WAIT_S ))
  until python3 "${HC}/phase0a/relay_health.py" > "${RUN_DIR}/grader_health.txt" 2>&1; do
    [ "$(date +%s)" -ge "${grader_deadline}" ] && { echo "grader not healthy after ${GRADER_WAIT_S}s"; tail -2 "${RUN_DIR}/grader_health.txt"; exit 1; }
    sleep 30
  done
  echo "grader healthy $(date -u)"
fi

run_driver() {
  local arm=$1 tasks=$2
  local tasks_dir
  tasks_dir=$(dirname "$(dirname "${tasks}")")
  docker run --rm --name "cc_drv_${arm}_${SLURM_JOB_ID}" --network host --user "$(id -u):$(id -g)" \
    -e HOME=/tmp -e PYTHONPATH="${HC}:$(dirname "$(dirname "${HC}")")" \
    -e CC_NODES_FILE="${NODEFILE[$arm]}" -e CC_RUNNER_TOKEN_FILE="${CC_SECRETS_DIR}/runner_token" \
    -e CC_GATEWAY_ADMIN_TOKEN_FILE="${CC_SECRETS_DIR}/gateway_admin_token" \
    -e HIP_SF_URL_FILE -e HIP_SANDBOX_TOKEN_FILE -e CC_SESSION_URLS="${SESS[$arm]}" -e CC_OUT="${REEVAL_OUT}/${arm}" \
    -e CC_STEP=0b -e CC_TASKS="${tasks}" -e CC_TASK_LIMIT=0 -e CC_SAMPLES="${CC_SAMPLES}" \
    -e CC_CONCURRENCY="${ARM_CONCURRENCY}" -e CC_CONCURRENCY_FILE="${REEVAL_OUT}/${arm}/concurrency" -e CC_RESUME=1 -e CC_TEMPERATURE="${CC_TEMPERATURE}" \
    -e CC_CONTEXT="${CC_CONTEXT}" -e CC_MAX_OUT="${CC_MAX_OUT}" -e CC_STOP_MARGIN="${CC_STOP_MARGIN}" \
    -e CC_MAX_CALLS="${CC_MAX_CALLS}" -e CC_WALL_S="${CC_WALL_S}" \
    -e CC_CHECKS_COMPILE="${CC_CHECKS_COMPILE}" -e CC_CHECKS_CORRECTNESS="${CC_CHECKS_CORRECTNESS}" \
    -e CC_CHECKS_PERF="${CC_CHECKS_PERF}" -e CC_CHECKS_COUNTERS=0 -e CC_COUNTERS=0 -e CC_KB=1 \
    -e CC_CHECKS_UNLIMITED="${CC_CHECKS_UNLIMITED}" -e CC_TRACK_BEST="${CC_TRACK_BEST}" \
    -e CC_TARGET_LANGUAGE -e CC_KERNEL_FILE -e CC_AKA_V3_ROOT -e CC_GPU_RUN="${CC_GPU_RUN}" -e CC_COMPACT_AT="${CC_COMPACT_AT}" \
    -e CC_FINAL_CALLS -e CC_FINAL_AT_S_LEFT -e CC_FINAL_RESERVE_TOKENS -e CC_FINAL_OUT_TOKENS -e CC_FINAL_CHECKS \
    -e CC_REWARD -e CC_REWARD_KERNEL -e CC_S_TASK_DEFAULT -e CC_SERVED_MODEL \
    -v /home/yuankach:/home/yuankach:ro -v "${REEVAL_OUT}/${arm}:${REEVAL_OUT}/${arm}" -v "${CC_RUN_DIR}:${CC_RUN_DIR}:ro" \
    -v "${tasks_dir}:${tasks_dir}:ro" -v "$(dirname "${HIP_SF_URL_FILE}"):$(dirname "${HIP_SF_URL_FILE}"):ro" \
    "${IMAGE}" python3 "${HC}/hip_cc_phase0.py" > "${RUN_DIR}/driver-${arm}.log" 2>&1
  echo "driver ${arm} exit $? $(date -u)"
}
# docker -v creates a missing host dir as root (e.g. a stale NFS view after the out dir was moved); the driver
# then cannot write episodes.jsonl. Check from inside the same container setup, as the driver user.
for arm in "${ARM_A}" "${ARM_B}"; do
  docker run --rm --user "$(id -u):$(id -g)" -v "${REEVAL_OUT}/${arm}:/out" "${IMAGE}" touch /out/.writable \
    || { echo "${REEVAL_OUT}/${arm} is not writable by $(id -un) inside the driver container"; exit 1; }
done
echo "drivers start $(date -u)"
run_driver "${ARM_A}" "${CC_TASKS_A}" &
DA=$!
run_driver "${ARM_B}" "${CC_TASKS_B}" &
DB=$!
wait "${DA}" "${DB}"
echo "REEVAL FINISHED $(date -u); results ${REEVAL_OUT}/{${ARM_A},${ARM_B}}/episodes.jsonl"
