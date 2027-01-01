#!/bin/bash
#SBATCH --job-name=glm53-hip-cc-rl
#SBATCH --account=amd-rccl-guest
#SBATCH --partition=amd-arad-burst
#SBATCH --qos=low
#SBATCH --nodes=12
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:mi300x:8
#SBATCH --exclusive
#SBATCH --time=04:00:00
#SBATCH --signal=B:USR1@180
#SBATCH --output=/shared_inference/yuankach/glm53/logs/hip-cc-rl-%j.out
# GLM-5.3-Flash HIP-kernel GRPO with Claude Code episodes (plan §3, S1/S2/main run).
# Derived from run_glm53_hip_rl.sbatch with no sandbox nodes: grading is on the Crusoe HIP pool
# behind the relay in HIP_SF_URL_FILE, and every Ray node also runs cc_node.sh (cc-gateway and
# cc-runner with CPU-only rollout containers).
#   nodes 0..TRAINER_NODES-1        trainer (Ray), PP=8, CP_SIZE (default 8), CC_CONTAINERS_TRAINER containers
#   next ROLLOUT_NODES nodes        SGLang rollout (Ray), one TP8 engine per node, CC_CONTAINERS_ROLLOUT containers
# Checkpoint: HF_CHECKPOINT (default the base model). DRY_RUN=1 prints the role map and exits.
# --export carries file paths only; runner/gateway tokens are minted under ~/.hip_cc and shredded at exit.
set -euo pipefail
# Slurm's time limit runs from its StartTime, which includes the node prolog (it has stalled for over an hour).
JOB_START=${SLURM_JOB_START_TIME:-$(date +%s)}
echo "chunk budget starts $(date -u -d "@${JOB_START}" +%FT%TZ) (Slurm StartTime); script started $(date -u +%FT%TZ)"
# CC_CHUNK_GROUP (submit-flydsl-base.sh): a scaled-out chunk and its fallback are queued together; the first to start
# takes the lock and cancels the others. A requeued winner finds its own ID in the lock and goes on.
if [ -n "${CC_CHUNK_GROUP:-}" ]; then
  if mkdir "${CC_CHUNK_GROUP}.lock" 2>/dev/null; then
    echo "${SLURM_JOB_ID}" > "${CC_CHUNK_GROUP}.lock/owner"
    for j in $(cat "${CC_CHUNK_GROUP}" 2>/dev/null); do [ "${j}" = "${SLURM_JOB_ID}" ] || scancel "${j}" || true; done
    echo "chunk group ${CC_CHUNK_GROUP}: started first, cancelled the other jobs"
  elif [ "$(cat "${CC_CHUNK_GROUP}.lock/owner" 2>/dev/null)" != "${SLURM_JOB_ID}" ]; then
    echo "chunk group ${CC_CHUNK_GROUP}: job $(cat "${CC_CHUNK_GROUP}.lock/owner" 2>/dev/null) started first; exiting"
    exit 0
  fi
fi
SNAP=/shared_inference/yuankach/glm53/logs/hip-cc-rl-${SLURM_JOB_ID}/scripts
mkdir -p "${SNAP}"
HC=${HC:-/home/yuankach/hip-cc/miles/examples/hip_cc}
cp /home/yuankach/Miles-Primus/scripts/{env.sh,node_setup.sh,mhc_rocm_patch.py,kpool_triton_patch.py,kpool_indexer_kernels.py} "${SNAP}/"
cp "${HC}"/{hip_cc_agent.py,hip_grader_client.py,hip_cc_sampling.py,hip_cc_reward.py,hip_cc_schedule.py} "${HC}/scripts/cc_node.sh" "${HC}/scripts/run-glm5.3-flash-bf16-hip-cc-rl.sh" "${SNAP}/"
# Durable episode buffer (--custom-async-data-buffer-path durable_buffer.DurableDataBuffer) is imported from SNAP.
[ -f "${HC}/flydsl_rl/pool/durable_buffer.py" ] && cp "${HC}/flydsl_rl/pool/durable_buffer.py" "${SNAP}/"
# Persistent rollout pool (flydsl_rl/pool): POOL_ROLE=cell runs engines that publish groups to POOL_ROOT until
# POOL_RELEASE_AT; POOL_ROLE=trainer trains from POOL_ROOT and pushes weights to every live cell's engines.
if [ -n "${POOL_ROLE:-}" ]; then
  [ -n "${POOL_ROOT:-}" ] || { echo "POOL_ROLE=${POOL_ROLE} needs POOL_ROOT"; exit 1; }
  mkdir -p "${SNAP}/flydsl_rl/pool" && cp "${HC}"/flydsl_rl/pool/*.py "${SNAP}/flydsl_rl/pool/"
  pool_limit=$(( JOB_START + ${TIME_LIMIT_MIN:-240} * 60 ))
  case "${POOL_ROLE}" in
    cell)
      export POOL_CELL_ID=${POOL_CELL_ID:-cell-${SLURM_JOB_ID}}
      export POOL_DRAIN_AT=${POOL_DRAIN_AT:-$(( pool_limit - ${POOL_DRAIN_MARGIN_MIN:-25} * 60 ))}
      export POOL_RELEASE_AT=${POOL_RELEASE_AT:-$(( pool_limit - ${POOL_RELEASE_MARGIN_MIN:-10} * 60 ))}
      # each cell appends filter decisions to its own file; PoolClaimDataSource reads them all
      mkdir -p "${POOL_ROOT}/task-stats" "${POOL_ROOT}/concurrency"
      export CC_TASK_STATS=${POOL_ROOT}/task-stats/${POOL_CELL_ID}.jsonl CC_CONC_LOG=${POOL_ROOT}/concurrency/${POOL_CELL_ID}.jsonl ;;
    trainer)
      export MILES_ENTRY=${SNAP}/flydsl_rl/pool/train_pool.py
      export MILES_INITIAL_WEIGHT_VERSION=$(python3 -c "import json,sys
try: print(json.load(open(sys.argv[1]))['publish'])
except FileNotFoundError: print(0)" "${POOL_ROOT}/weights/current.json") ;;
    *) echo "POOL_ROLE must be cell or trainer"; exit 1 ;;
  esac
  echo "pool ${POOL_ROLE}: root ${POOL_ROOT} cell ${POOL_CELL_ID:-} drain ${POOL_DRAIN_AT:-} release ${POOL_RELEASE_AT:-} base ${MILES_INITIAL_WEIGHT_VERSION:-}"
fi
SCRIPTS=${SNAP}
export SHARED_ROOT=${SHARED_ROOT:-/shared_inference/yuankach/glm53}
# shellcheck disable=SC1091
source "${SCRIPTS}/env.sh"
export MILES_DIR=${CC_MILES_DIR:-/home/yuankach/hip-cc/miles}

# Unconditional: env.sh already defaulted SHARED_CKPT to the base model.
export SHARED_CKPT=${HF_CHECKPOINT:-${SHARED_ROOT}/models/GLM-5.3-Flash-bf16}
export STAGED_CKPT=${LOCAL_ROOT}/$(basename "${SHARED_CKPT}")
if [ "${CKPT_MODE}" = local ]; then
  export HF_CKPT=${STAGED_CKPT}
  export ROLLOUT_DUMMY_LOAD=${ROLLOUT_DUMMY_LOAD:-0}
else
  export HF_CKPT=${SHARED_CKPT}
  export ROLLOUT_DUMMY_LOAD=${ROLLOUT_DUMMY_LOAD:-1}
fi

TRAIN_NODES=${TRAINER_NODES:-8}
ROLLOUT_NODES=${ROLLOUT_NODES:-4}
[ "${SANDBOX_NODES:-0}" = 0 ] || { echo "hip-cc runs use no sandbox nodes (SANDBOX_NODES=0)"; exit 1; }
# ROLLOUT_ONLY=1 (smoke tests): no trainer nodes, Miles --debug-rollout-only; TRAIN_NODES still picks the PP layout.
ALLOC_TRAIN=${TRAIN_NODES}
if [ "${ROLLOUT_ONLY:-0}" = 1 ]; then
  ALLOC_TRAIN=0
  MILES_EXTRA_ARGS="${MILES_EXTRA_ARGS:-} --debug-rollout-only"
fi
RAY_NODES=$(( ALLOC_TRAIN + ROLLOUT_NODES ))
[ "${SLURM_NNODES}" -ge "${RAY_NODES}" ] || { echo "need ${RAY_NODES} nodes"; exit 1; }
[ -f "${SGLANG_PATCH}" ] || { echo "missing ${SGLANG_PATCH}"; exit 1; }
[ -n "${TURBO_WHEEL}" ] || { echo "missing turbo wheel"; exit 1; }
[ -f "${SHARED_CKPT}/model.safetensors.index.json" ] || { echo "missing ${SHARED_CKPT}"; exit 1; }
[ -f "${SHARED_CKPT}/chat_template.jinja" ] || { echo "missing chat template"; exit 1; }

mapfile -t ALL_NODES < <(scontrol show hostnames "${SLURM_JOB_NODELIST}")
RAY_LIST=$(IFS=,; echo "${ALL_NODES[*]:0:${RAY_NODES}}")
host_ip() { srun --overlap -N1 -n1 -w "$1" bash -c "ip -4 -o addr show ${SOCKET_IFNAME} | awk '{print \$4}' | cut -d/ -f1"; }
export HEAD_IP=$(host_ip "${ALL_NODES[0]}")
# Ray sorts its one all-GPU placement group by node IP (miles/ray/placement_group.py), so the trainer
# ranks land on the TRAIN_NODES lowest-IP nodes, not on the first nodes of the allocation.
TRAINER_HOSTS=
[ "${ALLOC_TRAIN}" -gt 0 ] && TRAINER_HOSTS=$(srun --overlap --nodes="${RAY_NODES}" --ntasks="${RAY_NODES}" --ntasks-per-node=1 -w "${RAY_LIST}" \
  bash -c "echo \$(ip -4 -o addr show ${SOCKET_IFNAME} | awk '{print \$4}' | cut -d/ -f1) \$(hostname)" \
  | sort -t. -k1,1n -k2,2n -k3,3n -k4,4n | head -n "${ALLOC_TRAIN}" | awk '{print $2}' | tr '\n' ' ')
[ "$(wc -w <<< "${TRAINER_HOSTS}")" = "${ALLOC_TRAIN}" ] || { echo "trainer hosts by IP: '${TRAINER_HOSTS}'"; exit 1; }

RUN_LOG_DIR=${SHARED_ROOT}/logs/hip-cc-rl-${SLURM_JOB_ID}
export CC_RUN_DIR=${RUN_LOG_DIR}/cc
mkdir -p "${RUN_LOG_DIR}" "${CC_RUN_DIR}" "${RUN_LOG_DIR}/memory"
# A preempted job requeues under the same ID: drop the previous allocation's node list.
: > "${CC_RUN_DIR}/cc_nodes.txt"
rm -rf "${CC_RUN_DIR}/cc_nodes.d"
export HIP_SF_URL_FILE=${HIP_SF_URL_FILE:-${SHARED_ROOT}/hip-cc/crusoe_relay_url.txt}
export HIP_SANDBOX_TOKEN_FILE=${HIP_SANDBOX_TOKEN_FILE:-${HOME}/.hip_cc/crusoe_grader_token}
# CC_TARGET_LANGUAGE=flydsl: solution/kernel.py, the flydsl-cc-rollout image (LATEST-flydsl) and the aka_flydsl grader.
export CC_TARGET_LANGUAGE=${CC_TARGET_LANGUAGE:-hip}
if [ "${CC_TARGET_LANGUAGE}" = flydsl ]; then
  export CC_KERNEL_FILE=solution/kernel.py CC_GRADER_EXECUTOR=aka_flydsl
  export CC_IMAGE_REPO=${CC_IMAGE_REPO:-flydsl-cc-rollout} CC_IMAGE_LATEST=${CC_IMAGE_LATEST:-LATEST-flydsl}
fi
# Final submit round, reward, clock schedule, call bonus and concurrency gate (hip_cc_agent docstring): passed into
# the run container only when set, so unset ones keep the agent's defaults.
CC_PASS=""
for v in $(compgen -v | grep -E '^CC_(TARGET_LANGUAGE|KERNEL_FILE|FINAL_|REWARD|HYBRID_WEIGHTS|WRONG_FINAL_FACTOR|S_TASK_DEFAULT|SCHEDULE_FILE|CONC_|CLOCK_|BONUS_|STEP_LOG|VAL_SET|CHECKS_UNLIMITED|CHECKS_COMPILE|COMPACT_AT|BASH_TIMEOUT_MS|GPU_RUN|GRADE_CONCURRENCY|TASK_SKIP_SEED)' || true); do
  CC_PASS+="export ${v}=${!v}; "
done
# Step-time switches and the rollout pool's settings are read inside the run container, so they cross docker exec too.
for v in $(compgen -v | grep -E '^(MILES_(OVERLAP_STARTUP|FIRST_STEP_WARMUP|WARMUP_TOKENS|WEIGHT_UPDATE_PIPELINE|WEIGHT_UPDATE_PIPELINE_SELFCHECK|WEIGHT_UPDATE_PIPELINE_BEFORE_ROLLOUT|DURABLE_[A-Z_]+|INITIAL_WEIGHT_VERSION|ENTRY)|POOL_[A-Z_]+)$' || true); do
  CC_PASS+="export ${v}=${!v}; "
done
CC_TRAINER=${CC_CONTAINERS_TRAINER:-8}
CC_ROLLOUT=${CC_CONTAINERS_ROLLOUT:-32}
# Evaluated on each node by the cc_node launch: trainer hosts get CC_TRAINER containers.
CC_CAP_CMD="case ' ${TRAINER_HOSTS} ' in (*\" \$(hostname) \"*) echo ${CC_TRAINER};; (*) echo ${CC_ROLLOUT};; esac"
export CP_SIZE=${CP_SIZE:-8} MAX_TOKENS_PER_GPU=${MAX_TOKENS_PER_GPU:-16384}

echo "== role map (job ${SLURM_JOB_ID}, ${RUN_NAME:-glm53-hip-cc})"
for i in $(seq 0 $(( RAY_NODES - 1 ))); do
  if [[ " ${TRAINER_HOSTS} " == *" ${ALL_NODES[$i]} "* ]]; then role="trainer, CP ${CP_SIZE}x${MAX_TOKENS_PER_GPU}"; cap=${CC_TRAINER}
  else role="SGLang rollout engine (TP8)"; cap=${CC_ROLLOUT}; fi
  echo "node ${i} ${ALL_NODES[$i]}: ${role}; cc-runner x${cap} + cc-gateway$([ "$i" = 0 ] && echo '; Ray head, rollout driver')"
done
echo "containers: $(( ALLOC_TRAIN * CC_TRAINER + ROLLOUT_NODES * CC_ROLLOUT )) total; async concurrency ${ASYNC_MAX_CONCURRENT_SAMPLES:-32}"
echo "data: train ${HIP_TRAIN:-unset} val ${HIP_VAL:-unset}; ckpt ${HF_CKPT}; grader URLs ${HIP_SF_URL_FILE}"
echo "language ${CC_TARGET_LANGUAGE}: image ${CC_IMAGE_REPO:-hip-cc-rollout} (${CC_IMAGE_LATEST:-LATEST}); passed: ${CC_PASS:-none}"
if [ "${DRY_RUN:-0}" = 1 ]; then
  CC_SECRETS_DIR=/nonexistent srun --nodes="${RAY_NODES}" --ntasks="${RAY_NODES}" --ntasks-per-node=1 -w "${RAY_LIST}" \
    bash -c "CC_CONTAINERS_PER_NODE=\$(${CC_CAP_CMD}) DRY_RUN=1 bash ${SCRIPTS}/cc_node.sh"
  echo "DRY_RUN: nothing started"; exit 0
fi

export CC_SECRETS_DIR=${HOME}/.hip_cc/run-${SLURM_JOB_ID}
( umask 077; mkdir -p "${CC_SECRETS_DIR}"
  python3 -c "import secrets,sys; [open(f'{sys.argv[1]}/{n}', 'w').write(secrets.token_urlsafe(32)) for n in ('runner_token', 'gateway_admin_token')]" "${CC_SECRETS_DIR}" )

# The launcher submits training as miles_<time>_<pid> (--submission-id), so match any submission id, not
# only Ray's default raysubmit_ prefix.
stop_ray_jobs() {
  docker exec "${CNAME}" bash -c 'for j in $(ray job list --address=http://127.0.0.1:8265 2>/dev/null | grep -oE "submission_id=.[A-Za-z0-9_-]+" | cut -c16- | sort -u); do ray job stop --address=http://127.0.0.1:8265 "$j" >/dev/null 2>&1; done' || true
}

cleanup() {
  trap - EXIT USR1 TERM
  echo "cleanup $(date -u)"
  stop_ray_jobs
  srun --overlap --ntasks-per-node=1 bash -c "docker rm -f ${CNAME} cc_gw_${SLURM_JOB_ID} >/dev/null 2>&1; docker ps -aq --filter label=cc.job=${SLURM_JOB_ID} | xargs -r docker rm -f >/dev/null 2>&1; true" || true
  shred -u "${CC_SECRETS_DIR}"/* 2>/dev/null || true
  rmdir "${CC_SECRETS_DIR}" 2>/dev/null || true
}
# CC_RESUBMIT: a script that sbatches the next chunk with this run's exports (CC_AFTER is this job).
# Runs once per job attempt, at a chunk stop or on the time-limit signal; never on TERM (preemption
# requeues this job under the same ID, and scancel must not chain).
resubmit_next() {
  local d=${SHARED_ROOT}/ckpt/${RUN_NAME:-glm53-hip-cc}
  local mark=${d}/RESUBMITTED_${SLURM_JOB_ID}_${SLURM_RESTART_COUNT:-0}
  [ -n "${CC_RESUBMIT:-}" ] || return 0
  [ -f "${d}/DONE" ] || [ -f "${d}/NO_RESUBMIT" ] || [ -f "${mark}" ] && return 0
  touch "${mark}"
  CC_AFTER=${SLURM_JOB_ID} bash "${CC_RESUBMIT}" && echo "next chunk submitted" || echo "resubmit failed"
}
trap cleanup EXIT
trap 'echo "caught time-limit signal"; resubmit_next; exit 1' USR1
trap 'echo "caught TERM"; exit 1' TERM

# CC_CKPT_PREFETCH=1: the NFS server gives ~1 GB/s in total, so the 8-node dist-ckpt load is read-bound (~10 min).
# Start reading each trainer node's own rank files into its page cache now, while containers, engines and the
# model come up; the load then reads from memory. Trainer ranks 8n..8n+7 sit on the n-th lowest-IP trainer host.
if [ "${CC_CKPT_PREFETCH:-0}" = 1 ] && [ -f "${SHARED_ROOT}/ckpt/${RUN_NAME:-glm53-hip-cc}/latest_checkpointed_iteration.txt" ]; then
  PF_DIR=${SHARED_ROOT}/ckpt/${RUN_NAME:-glm53-hip-cc}
  PF_ITER=${PF_DIR}/iter_$(printf %07d "$(cat "${PF_DIR}/latest_checkpointed_iteration.txt")")
  n=0
  for h in ${TRAINER_HOSTS}; do
    srun --overlap -N1 -n1 -w "${h}" bash -c "s=\$(date +%s); g=0
      for r in \$(seq $(( 8 * n )) $(( 8 * n + 7 ))); do f=${PF_ITER}/__\${r}_0.distcp; [ -f \$f ] || continue
        g=\$(( g + \$(stat -c %s \$f) )); dd if=\$f of=/dev/null bs=16M status=none & done
      cat ${PF_ITER}/.metadata ${PF_ITER}/common.pt > /dev/null 2>&1; wait
      echo \"\$(hostname) prefetched \$(( g / 1000000000 )) GB of ${PF_ITER} in \$(( \$(date +%s) - s )) s\"" \
      >> "${RUN_LOG_DIR}/prefetch.log" 2>&1 &
    n=$(( n + 1 ))
  done
  echo "checkpoint prefetch started for ${PF_ITER} on ${n} trainer nodes (${RUN_LOG_DIR}/prefetch.log)"
fi

# Every node must reproduce the published image ID before any container starts on any node.
srun --nodes="${RAY_NODES}" --ntasks="${RAY_NODES}" --ntasks-per-node=1 --kill-on-bad-exit=1 -w "${RAY_LIST}" \
  bash "${SCRIPTS}/cc_node.sh" verify || { echo "image verification failed; no containers started"; exit 1; }

# cc nodes come up in parallel with the Ray cluster. The step stays alive on the runners.
srun --overlap --nodes="${RAY_NODES}" --ntasks="${RAY_NODES}" --ntasks-per-node=1 -w "${RAY_LIST}" \
  bash -c "export CC_CONTAINERS_PER_NODE=\$(${CC_CAP_CMD}); exec bash ${SCRIPTS}/cc_node.sh" \
  > "${CC_RUN_DIR}/cc_node.log" 2>&1 &
CC_PID=$!

srun --nodes="${RAY_NODES}" --ntasks="${RAY_NODES}" --ntasks-per-node=1 --kill-on-bad-exit=1 \
  -w "${RAY_LIST}" bash "${SCRIPTS}/node_setup.sh"
srun --overlap --nodes="${RAY_NODES}" --ntasks="${RAY_NODES}" --ntasks-per-node=1 -w "${RAY_LIST}" \
  docker exec "${CNAME}" pip install -q pydantic requests >/dev/null
# The agent runs as root inside the run container, which may not read 0600 files on the NFS home:
# copy the three tokens over stdin into the container's own filesystem (0600, never argv).
srun --overlap --nodes="${RAY_NODES}" --ntasks="${RAY_NODES}" --ntasks-per-node=1 -w "${RAY_LIST}" bash -c "
  set -e
  for pair in runner_token:${CC_SECRETS_DIR}/runner_token gateway_admin_token:${CC_SECRETS_DIR}/gateway_admin_token \
              grader_token:${HIP_SANDBOX_TOKEN_FILE}; do
    docker exec -i ${CNAME} sh -c \"umask 077; mkdir -p /run/hipcc; cat > /run/hipcc/\${pair%%:*}\" < \${pair#*:}
  done"

for _ in $(seq 1 60); do
  gpus=$(docker exec "${CNAME}" python3 -c "import ray; ray.init(address='auto', logging_level='ERROR'); print(int(ray.cluster_resources().get('GPU', 0)))" 2>/dev/null || echo 0)
  [ "${gpus}" -ge $(( RAY_NODES * 8 )) ] && break
  sleep 5
done
echo "ray cluster GPUs: ${gpus} (sandbox nodes are excluded)"
[ "${gpus}" -ge $(( RAY_NODES * 8 )) ]
for _ in $(seq 1 60); do
  docker exec "${CNAME}" ray job submit --address=http://127.0.0.1:8265 --no-wait -- true >/dev/null 2>&1 && break
  sleep 5
done

echo "waiting for ${RAY_NODES} cc nodes"
cc_up() { find "${CC_RUN_DIR}/cc_nodes.d" -type f 2>/dev/null | wc -l; }
for _ in $(seq 1 180); do
  [ "$(cc_up)" -ge "${RAY_NODES}" ] && break
  if ! kill -0 "${CC_PID}" 2>/dev/null; then echo "cc_node step died"; tail -80 "${CC_RUN_DIR}/cc_node.log"; exit 1; fi
  sleep 5
done
[ "$(cc_up)" -ge "${RAY_NODES}" ] || { echo "cc nodes not up"; tail -80 "${CC_RUN_DIR}/cc_node.log"; exit 1; }
cat "${CC_RUN_DIR}"/cc_nodes.d/* > "${CC_RUN_DIR}/cc_nodes.txt.tmp" && mv "${CC_RUN_DIR}/cc_nodes.txt.tmp" "${CC_RUN_DIR}/cc_nodes.txt"
cat "${CC_RUN_DIR}/cc_nodes.txt"

NET_ENV="export NCCL_SOCKET_IFNAME=${SOCKET_IFNAME} GLOO_SOCKET_IFNAME=${SOCKET_IFNAME} TP_SOCKET_IFNAME=${SOCKET_IFNAME};"
if [ "${NET_MODE}" = tcp ]; then
  NET_ENV+=" export NCCL_IB_DISABLE=1;"
else
  NET_ENV+=" export NCCL_IB_HCA=mlx5_0,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_7,mlx5_8,mlx5_9 NCCL_IB_GID_INDEX=${NCCL_IB_GID_INDEX:-3};"
fi

HIP_TRAIN=${HIP_TRAIN:-${DATA_DIR}/hip/t2h/workspaces/train/manifest.jsonl}
HIP_VAL=${HIP_VAL:-${DATA_DIR}/hip/t2h/workspaces/t2h-eval128/manifest.jsonl}
[ -f "${HIP_TRAIN}" ] && [ -f "${HIP_VAL}" ]

CKPT_DIR=${SHARED_ROOT}/ckpt/${RUN_NAME:-glm53-hip-cc}
LATEST=${CKPT_DIR}/latest_checkpointed_iteration.txt
mkdir -p "${CKPT_DIR}"
if [ -f "${CKPT_DIR}/DONE" ]; then echo "run ${CKPT_DIR} already DONE"; exit 0; fi
CKPT_ARGS="--save ${CKPT_DIR} --save-interval ${SAVE_INTERVAL:-1000000} --save-trigger-sentinel ${CKPT_DIR}/SAVE_NOW"
if [ -f "${LATEST}" ]; then
  CKPT_ARGS+=" --load ${CKPT_DIR}"
  echo "resuming from ${CKPT_DIR} iteration $(cat "${LATEST}")"
fi
rm -f "${CKPT_DIR}/SAVE_NOW" "${CKPT_DIR}/CHUNK_STOPPED"

export PYTHONPATH="${SNAP}${PYTHONPATH:+:${PYTHONPATH}}"
# Cold Triton caches cost ~30 min of FLA autotune/compile in the first train step: copy a shared seed
# into each node's local cache (no overwrite) before training starts.
if [ -n "${CC_TRITON_SEED:-}" ] && [ -d "${CC_TRITON_SEED}" ]; then
  srun --overlap --nodes="${RAY_NODES}" --ntasks="${RAY_NODES}" --ntasks-per-node=1 -w "${RAY_LIST}" \
    bash -c "mkdir -p ${TRITON_CACHE_DIR} 2>/dev/null; [ -w ${TRITON_CACHE_DIR} ] || { echo \"\$(hostname): ${TRITON_CACHE_DIR} not writable, seed skipped\"; exit 0; }
      for s in ${CC_TRITON_SEED} ${CC_TRITON_WRITEBACK:-}; do [ -d \$s ] || continue; cd \$s && for d in *; do [ -e ${TRITON_CACHE_DIR}/\$d ] || cp -r \$d ${TRITON_CACHE_DIR}/ 2>/dev/null; done; done; exit 0" \
    && echo "triton cache seeded from ${CC_TRITON_SEED} ${CC_TRITON_WRITEBACK:-}" || echo "triton cache seed failed (continuing)"
fi
# Each node adds the kernels it compiled this chunk to CC_TRITON_WRITEBACK (never overwriting an entry), so
# nodes new to the run start with every shape seen so far.
triton_writeback() {
  [ -n "${CC_TRITON_WRITEBACK:-}" ] || return 0
  mkdir -p "${CC_TRITON_WRITEBACK}"
  local left=$(( JOB_START + ${TIME_LIMIT_MIN:-240} * 60 - $(date +%s) - 120 ))
  [ "${left}" -gt 60 ] || return 0
  timeout $(( left < 600 ? left : 600 )) srun --overlap --nodes="${RAY_NODES}" --ntasks="${RAY_NODES}" --ntasks-per-node=1 -w "${RAY_LIST}" \
    bash -c "cd ${TRITON_CACHE_DIR} 2>/dev/null || exit 0; n=0
      for d in \$(find . -mindepth 1 -maxdepth 1 -type d -newermt @${JOB_START} -printf '%f\n'); do
        { [ -e ${CC_TRITON_WRITEBACK}/\$d ] || [ -e ${CC_TRITON_SEED:-/nonexistent}/\$d ]; } && continue
        t=${CC_TRITON_WRITEBACK}/.tmp.\$(hostname).\$d
        cp -r \$d \$t 2>/dev/null && mv -T \$t ${CC_TRITON_WRITEBACK}/\$d 2>/dev/null && n=\$((n+1)); rm -rf \$t
      done; echo \"\$(hostname): wrote back \$n triton cache entries\"" || echo "triton write-back failed (continuing)"
}
[ -f "${RUN_LOG_DIR}/train.log" ] && mv "${RUN_LOG_DIR}/train.log" "${RUN_LOG_DIR}/train.log.$(date +%s)"

docker exec "${CNAME}" bash -c "
  ${NET_ENV}
  export MASTER_ADDR=${HEAD_IP} no_proxy=${HEAD_IP},127.0.0.1,localhost
  export HF_CKPT=${HF_CKPT} DATA_DIR=${DATA_DIR} TURBO_PYTHONPATH=${TURBO_PYTHONPATH}
  export TRITON_CACHE_DIR=${TRITON_CACHE_DIR} PRIMUS_WORKSPACE=${RUN_LOG_DIR}/primus
  export NCCL_DEBUG=${NCCL_DEBUG:-WARN} NCCL_DEBUG_SUBSYS=${NCCL_DEBUG_SUBSYS:-INIT}
  export PRIMUS_DSA_DKV_SAFE=${PRIMUS_DSA_DKV_SAFE:-1} PRIMUS_DSA_BWD_NUM_STAGES=${PRIMUS_DSA_BWD_NUM_STAGES:-1} PRIMUS_DSA_BWD_R_CHUNK=${PRIMUS_DSA_BWD_R_CHUNK:-}
  export MILES_SGLANG_DUMMY_LOAD=${ROLLOUT_DUMMY_LOAD}
  export CC_NODES_FILE=${CC_RUN_DIR}/cc_nodes.txt CC_RUNNER_TOKEN_FILE=/run/hipcc/runner_token
  export CC_GATEWAY_ADMIN_TOKEN_FILE=/run/hipcc/gateway_admin_token
  export HIP_SF_URL_FILE=${HIP_SF_URL_FILE} HIP_SANDBOX_TOKEN_FILE=/run/hipcc/grader_token
  export CC_CONTEXT=${CC_CONTEXT:-131072} CC_MAX_OUT=${CC_MAX_OUT:-16384} CC_STOP_MARGIN=${CC_STOP_MARGIN:-4096}
  export CC_MAX_CALLS=${CC_MAX_CALLS:-40} CC_WALL_S=${CC_WALL_S:-1200} CC_HEALTHY_FLOOR=${CC_HEALTHY_FLOOR:-8}
  export CC_CHECKS_CORRECTNESS=${CC_CHECKS_CORRECTNESS:-10} CC_CHECKS_PERF=${CC_CHECKS_PERF:-4} CC_CHECKS_COUNTERS=${CC_CHECKS_COUNTERS:-1}
  export CC_COUNTERS=${CC_COUNTERS:-0} CC_KB=${CC_KB:-1}
  ${CC_PASS}
  export CC_TRACK_BEST=${CC_TRACK_BEST:-0} HIP_DATA_SOURCE=${HIP_DATA_SOURCE:-} CC_TASK_STATS=${CC_TASK_STATS:-${CKPT_DIR}/task-stats.jsonl}
  export CC_GROUP_NOISE_K=${CC_GROUP_NOISE_K:-1.5} CC_GRADER_LOG_SD=${CC_GRADER_LOG_SD:-0.031} CC_GROUP_MIN_STD=${CC_GROUP_MIN_STD:-0}
  export CC_TASK_SKIP_STEP=${CC_TASK_SKIP_STEP:-0.4} CC_TASK_SKIP_CAP=${CC_TASK_SKIP_CAP:-0.8}
  export CC_EPISODE_LOG=${RUN_LOG_DIR}/episodes.jsonl CC_EVAL_LOG=${RUN_LOG_DIR}/eval.jsonl
  export DYNAMIC_FILTER=${DYNAMIC_FILTER:-} EVAL_CONFIG=${EVAL_CONFIG:-} N_SAMPLES_PER_EVAL_PROMPT=${N_SAMPLES_PER_EVAL_PROMPT:-1}
  export TRAIN_PYTORCH_ALLOC_CONF=${TRAIN_PYTORCH_ALLOC_CONF:-} TRAIN_HSA_NO_SCRATCH_RECLAIM=${TRAIN_HSA_NO_SCRATCH_RECLAIM:-}
  export MILES_MEMORY_LOG_DIR=${RUN_LOG_DIR}/memory MILES_CUDA_MEMORY_FRACTION=${MILES_CUDA_MEMORY_FRACTION:-} MILES_CLEAR_MEMORY_PER_PHASE=${MILES_CLEAR_MEMORY_PER_PHASE:-}
  export MILES_WEIGHT_UPDATE_GATHER_PP=${MILES_WEIGHT_UPDATE_GATHER_PP:-} MILES_MEMORY_AFTER_FIRST_BACKWARD=${MILES_MEMORY_AFTER_FIRST_BACKWARD:-}
  export MILES_WEIGHT_UPDATE_BUCKET_TIMING=${MILES_WEIGHT_UPDATE_BUCKET_TIMING:-} MILES_WEIGHT_UPDATE_BUCKET_TIMING_DIR=${RUN_LOG_DIR}/bucket-timing
  export SGLANG_RADIX_CACHE=${SGLANG_RADIX_CACHE:-1} SGLANG_MEM_FRACTION=${SGLANG_MEM_FRACTION:-0.8}
  export MILES_ROLLOUT_ENV_NCCL_MAX_P2P_NCHANNELS=${ROLLOUT_NCCL_MAX_P2P_NCHANNELS:-}
  export HIP_TRAIN=${HIP_TRAIN} HIP_VAL=${HIP_VAL}
  export SGLANG_PROFILE=${SGLANG_PROFILE:-rocm}
  export SGLANG_DIR=${SGLANG_DIR:-/home/yuankach/Miles-Primus/sglang-yk/python}
  export AITER_CONFIG_FMOE=${AITER_CONFIG_FMOE:-${SHARED_ROOT}/aiter_configs/tuned_fmoe_mi300.csv}
  export SGLANG_R3_KEEP_ROUTING_ON_RETRACT=${SGLANG_R3_KEEP_ROUTING_ON_RETRACT:-1}
  export PYTHONPATH=${PYTHONPATH}
  export PRIMUS_DIR=${RUN_PRIMUS_DIR:-${PRIMUS_DIR}}
  export CP_SIZE=${CP_SIZE} MAX_TOKENS_PER_GPU=${MAX_TOKENS_PER_GPU}
  export MILES_DIR=${MILES_DIR}
  cd ${MILES_DIR}
  TRAIN_NODES=${TRAIN_NODES} ROLLOUT_NODES=${ROLLOUT_NODES} \
    NUM_ROLLOUT=${NUM_ROLLOUT:-100} EVAL_INTERVAL=${EVAL_INTERVAL:-100000} \
    ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-8} N_SAMPLES_PER_PROMPT=${N_SAMPLES_PER_PROMPT:-8} \
    ASYNC_MAX_CONCURRENT_SAMPLES=${ASYNC_MAX_CONCURRENT_SAMPLES:-32} \
    ROLLOUT_MAX_RESPONSE_LEN=${ROLLOUT_MAX_RESPONSE_LEN:-65536} \
    ROLLOUT_MAX_PROMPT_LEN=${ROLLOUT_MAX_PROMPT_LEN:-65536} \
    bash ${SCRIPTS}/run-glm5.3-flash-bf16-hip-cc-rl.sh ${CKPT_ARGS} ${MILES_EXTRA_ARGS:-}
" > "${RUN_LOG_DIR}/train.log" 2>&1 &
TRAIN_PID=$!
echo "training log: ${RUN_LOG_DIR}/train.log"

save_before_limit() {
  local limit_min=${TIME_LIMIT_MIN:-240} margin=${SAVE_MARGIN_MIN:-75}
  local wait_s=$(( (limit_min - margin) * 60 - ($(date +%s) - JOB_START) ))
  [ "${wait_s}" -gt 0 ] && sleep "${wait_s}"
  echo "$(date -u) time-limit save: touching ${CKPT_DIR}/SAVE_NOW"
  touch "${CKPT_DIR}/SAVE_NOW"
  local before; before=$(stat -c %Y "${LATEST}" 2>/dev/null || echo 0)
  while [ "$(stat -c %Y "${LATEST}" 2>/dev/null || echo 0)" -le "${before}" ]; do sleep 30; done
  echo "$(date -u) checkpoint iteration $(cat "${LATEST}") saved; stopping this chunk"
  touch "${CKPT_DIR}/CHUNK_STOPPED"
  stop_ray_jobs
}

# CC_SAVE_POLICY=predictive: the trainer checks SAVE_NOW after each step, so touch it during the last step whose
# end still leaves room for one save; SAVE_MARGIN_MIN stays as the fallback trigger (e.g. no step has finished).
# Step length is the max of the last three step-to-step intervals in train.log ('perf/step_time' once per step).
save_predictive() {
  local limit=$(( JOB_START + ${TIME_LIMIT_MIN:-240} * 60 ))
  local save_s=$(( ${SAVE_EST_MIN:-16} * 60 )) safety_s=$(( ${SAVE_SAFETY_MIN:-4} * 60 ))
  local hard=$(( limit - ${SAVE_MARGIN_MIN:-75} * 60 ))
  local log="${RUN_LOG_DIR}/train.log" off=0 last_end=0 steps=0 now s_est n
  local -a ends=()
  while :; do
    sleep "${SAVE_POLL_S:-20}"; now=$(date +%s)
    if [ -f "${log}" ]; then
      n=$(tail -c +$(( off + 1 )) "${log}" 2>/dev/null | grep -a -c -F "'perf/step_time'" || true)
      off=$(stat -c %s "${log}" 2>/dev/null || echo "${off}")
      if [ "${n:-0}" -gt 0 ]; then ends+=("${now}"); last_end=${now}; steps=$(( steps + n )); fi
    fi
    s_est=$(( ${STEP_EST_MIN:-22} * 60 ))
    if [ "${#ends[@]}" -ge 2 ]; then
      s_est=0
      for i in $(seq $(( ${#ends[@]} > 4 ? ${#ends[@]} - 3 : 1 )) $(( ${#ends[@]} - 1 ))); do
        d=$(( ends[i] - ends[i-1] )); [ "${d}" -gt "${s_est}" ] && s_est=${d}
      done
    fi
    if [ "${last_end}" -gt 0 ] && [ $(( last_end + 2 * s_est + save_s + safety_s )) -gt "${limit}" ]; then
      echo "$(date -u) predictive save: ${steps} steps done, step est $(( s_est / 60 )) min, $(( (limit - now) / 60 )) min left"
      break
    fi
    if [ "${now}" -ge "${hard}" ]; then echo "$(date -u) predictive save: fallback margin reached"; break; fi
  done
  echo "$(date -u) time-limit save: touching ${CKPT_DIR}/SAVE_NOW"
  touch "${CKPT_DIR}/SAVE_NOW"
  local before; before=$(stat -c %Y "${LATEST}" 2>/dev/null || echo 0)
  while [ "$(stat -c %Y "${LATEST}" 2>/dev/null || echo 0)" -le "${before}" ]; do sleep 30; done
  echo "$(date -u) checkpoint iteration $(cat "${LATEST}") saved; stopping this chunk; $(( (limit - $(date +%s)) / 60 )) min left"
  touch "${CKPT_DIR}/CHUNK_STOPPED"
  stop_ray_jobs
}
if [ "${CC_SAVE_POLICY:-margin}" = predictive ]; then save_predictive & else save_before_limit & fi
SAVER_PID=$!

rc=0; wait ${TRAIN_PID} || rc=$?
kill ${SAVER_PID} 2>/dev/null || true
echo "RUN FINISHED rc=${rc} $(date -u)"
# A pool cell leaves by ending its rollout function after releasing its claims, which fails the Ray job.
if [ "${POOL_ROLE:-}" = cell ] && [ "${rc}" != 0 ] && python3 -c "import json,sys
sys.exit(0 if json.load(open(sys.argv[1])).get('state') == 'gone' else 1)" "${POOL_ROOT}/cells/${POOL_CELL_ID}.json" 2>/dev/null; then
  echo "pool cell ${POOL_CELL_ID} released its claims and left on schedule"
  triton_writeback
  exit 0
fi
if [ -f "${CKPT_DIR}/CHUNK_STOPPED" ]; then
  echo "chunk stopped after a time-limit save; the next job resumes from $(cat "${LATEST}")"
  resubmit_next
  triton_writeback
  exit 0
fi
if [ "${rc}" = 0 ] && grep -q "Job 'raysubmit_[A-Za-z0-9]*' succeeded" "${RUN_LOG_DIR}/train.log"; then
  touch "${CKPT_DIR}/DONE"
fi
triton_writeback
exit ${rc}
