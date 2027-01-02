#!/bin/bash
#SBATCH --job-name=mlperf-ttt-397b
#SBATCH --partition=amd-spur-v2
#SBATCH --account=amd-primus-cicd
#SBATCH --qos=amd-primus-cicd-qos
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/shared_nfs/yuankach/mlperf-rl/logs/ttt-%j.out
# MLPerf time-to-target for the 397B SWE task on Crusoe MI355X: TRAIN_NODES (4) trainer nodes and the rest of the
# allocation as rollout nodes (one TP8 SGLang engine each) behind one Infera router.
#   Runs run_397b.sh with the validation eval (pass@4 over 251 tasks x 4). A watcher in this script appends every
#   eval to TTT_DIR/evals.tsv and, once pass@4 >= TARGET, writes TTT_DIR/DONE and stops the run.
#   Eval cadence: base model (step 0, unless SKIP_EVAL_BEFORE_TRAIN=1), every EVAL_INTERVAL steps, and every step
#   from EVAL_FROM_STEP. MLPerf starts evaluating at step ceil(2.5 + 3840/GBS): 10 at GBS 512 (32 prompts x 16).
#   Resumes from the latest weights-only checkpoint in TTT_DIR/ckpt; TTT_DIR/save_interval containing 0 saves none.
# Inside an existing allocation (such as a `sleep infinity` hold job), run it as one step on the allocation's first
# node; every later step it starts names its host:
#   srun --jobid <job> --overlap -N1 -n1 -w <first node> bash ttt397.sbatch
# env: TTT_DIR, TARGET (0.69), ROLLOUT_BATCH_SIZE (32 prompts), NUM_ROLLOUT (20), EVAL_INTERVAL (1000, i.e. none),
#      EVAL_FROM_STEP (10), SAVE_INTERVAL (2), ROUTER (infera), TRAIN_NODES (4), PP_LAST_LAYERS, PERMUTE_FUSION,
#      CUDA_GRAPH_BS, CPU_ADAM, RECOMPUTE, PREFILL_GRAPH, PREFILL_DECODE_INTERVAL, PP_SIZE, PP_FIRST_LAYERS,
#      ADAM_STATE_OFFLOAD, MILES_CLEAR_MEMORY_AFTER_TRAIN, MILES_LOG_PEAK_MEMORY, MXFP8_EXPERTS, MXFP8_SEND,
#      SKIP_LOGPROB_PASS, MILES_LOG_STEP_DETAIL, PROFILE, PROFILE_RANKS, PROFILE_STEP_START, PROFILE_STEP_END,
#      PROFILE_VERBOSE, MILES_LAZY_PROMPT_DATA, MILES_DRAIN_DURING_SYNC, ROUTED_EXPERTS_ZSTD,
#      MILES_SYNTHETIC_WARMUP (run_397b.sh), MILES_CP_RELAYOUT_A2A (GDN CP relayout by all-to-all),
#      MILES_PIN_ROLLOUT_EXECUTOR_IP (node IP for the rollout executor; use the first pipeline stage's node),
#      MILES_PREFETCH_BATCH_IPS (trainer node IPs, comma-separated, to pull each batch to right after its put; the pulls
#      finish in list order, so list the last pipeline stage's node first), WS_DEBUG, RUN_ID (log names; default: job ID and restart count),
#      SWE_EVAL_DATA (empty: no eval at all; otherwise the last step is always evaluated),
#      EXPERT_DUMP_SYNCS, EXPERT_DUMP_LAYERS (save the trainer's BF16 experts of these syncs and layers in
#      TTT_DIR/expert-dump, for mxfp8_sync_check.py),
#      HEAD_NODE (the node for the Ray head, router and session server, with no Gym sandboxes; default: the job's
#      first node), GYM_EXCLUDE (comma-separated nodes that get no Gym sandboxes either, such as a node with too
#      little local disk for the task images),
#      SGLANG_LOG_DIR (one log file per SGLang engine, with its GPU forward seconds per prefill/decode category from
#      SGLang's device timer; default logs/sglang-RUN_ID, empty for none).
ulimit -Su $(ulimit -Hu)
S=${CRUSOE_SCRIPTS:-/shared_nfs/yuankach/mlperf-rl/work/miles-8e51ab0d/examples/primus/mlperf_rl_crusoe}
source $S/env.sh
R=${ROOT}
job=$SLURM_JOB_ID
RUN_ID=${RUN_ID:-$job-r${SLURM_RESTART_COUNT:-0}}
# A step of a hold job sees only its own node in SLURM_NNODES; the job's nodes are what this run uses.
NODES=$(scontrol show hostnames "$SLURM_JOB_NODELIST")
# RUN_NODES (comma-separated): run on these nodes of the hold only, leaving the others' containers alone.
if [ -n "${RUN_NODES:-}" ]; then
  for h in ${RUN_NODES//,/ }; do grep -qx "$h" <<<"$NODES" || { echo "=== RUN_NODES: $h is not a node of job $SLURM_JOB_ID"; exit 1; }; done
  NODES=$(tr , '\n' <<<"$RUN_NODES")
fi
if [ -n "${HEAD_NODE:-}" ]; then
  grep -qx "$HEAD_NODE" <<<"$NODES" || { echo "=== HEAD_NODE $HEAD_NODE is not a node of job $SLURM_JOB_ID"; exit 1; }
  NODES=$(printf '%s\n' "$HEAD_NODE"; grep -vx "$HEAD_NODE" <<<"$NODES")
fi
NN=$(wc -l <<<"$NODES")
TTT=${TTT_DIR:-$R/ttt/infera-gbs512}
mkdir -p $TTT
echo "=== start $(date -u) job=$job run=$RUN_ID nodes=$NN ttt=$TTT scripts=$S"; echo $NODES
[ -f $TTT/DONE ] && { echo "=== $TTT/DONE exists: $(cat $TTT/DONE)"; exit 0; }
ALL=$(paste -sd, <<<"$NODES")

# The container name must follow this job, also when the submitting shell exported a CNAME (env.sh).
export CNAME=mlperf_rl_$job
on_hosts $ALL bash -c 'docker ps -aq --filter name=^mlperf_rl_ | xargs -r docker rm -f >/dev/null'
on_hosts $ALL bash $S/start_container.sh
up=$(for h in $NODES; do srun --overlap -N1 -n1 -w $h bash -c "docker inspect -f '{{.State.Running}}' ${CNAME} 2>/dev/null" </dev/null & done | grep -c true)
echo "=== containers up on $up/$NN nodes"
[ "$up" = "$NN" ] || { echo "=== container start failed"; exit 1; }
# CLEAN_OH_SESSIONS=1: empty the OpenHands sessions folder, whose stale sessions slow every episode start. Done as root
# in the run container: Docker sandboxes of earlier runs left root-owned sessions there.
if [ "${CLEAN_OH_SESSIONS:-0}" = 1 ]; then
  OH=${WORK}/gym-ref/responses_api_agents/swe_agents/swe_openhands_setup/OpenHands/.eval_sessions
  srun --overlap -N1 -n1 -w $(head -1 <<<"$NODES") docker exec ${CNAME} bash -c \
    "echo OpenHands sessions before: \$(find $OH -mindepth 2 -maxdepth 2 | wc -l); find $OH -mindepth 2 -delete; echo after: \$(find $OH -mindepth 2 | wc -l)" </dev/null
fi
# Node names do not resolve on the compute nodes. Miles gives the trainer the GPUs of the lowest Ray node IPs and
# the rollout engines the rest (placement_group.py).
export NODE_IPS="$(for h in $NODES; do srun --overlap -N1 -n1 -w $h bash -c "echo \$(ip -4 -o addr show ${SOCKET_IFNAME} | awk '{split(\$4,a,\"/\"); print a[1]; exit}') \$(hostname -s)" </dev/null & done | sort -V)"
echo "$NODE_IPS"
TRAIN_NODES=${TRAIN_NODES:-4}
ROLLOUT_NODES=$(( NN - TRAIN_NODES ))
export ROLLOUT_HOSTS=$(tail -$ROLLOUT_NODES <<<"$NODE_IPS" | awk '{print $2}' | paste -sd,)
echo "=== rollout hosts $ROLLOUT_HOSTS"
SWE=$S/swe
# Gym episodes run on the host as this user; keep them off the Ray head, which serves the session server and router.
IFS=, read -r -a GH <<<"$(tail -n +2 <<<"$NODES" | grep -vxF -f <(tr ', ' '\n\n' <<<"${GYM_EXCLUDE:-}" | grep .) | paste -sd,)"
# PREWARM_IMAGES=1: import every task image on the Gym hosts first (a no-op for images already there).
if [ "${PREWARM_IMAGES:-0}" = 1 ]; then
  echo "=== prewarm images $(date -u)"
  on_hosts "$(IFS=,; echo "${GH[*]}")" bash $SWE/prewarm_images.sh
fi
export EPISODE_TIMING_TSV=${EPISODE_TIMING_TSV-$TTT/episode_timing-$RUN_ID.tsv}
echo "=== gym $(date -u) on ${GH[*]} ($(git -C ${WORK}/gym-ref log -1 --format='%h %D' 2>/dev/null)); episode timings $EPISODE_TIMING_TSV"
# GYM_HEAD_IP set: use the Gym already running there instead of starting one.
if [ -n "${GYM_HEAD_IP:-}" ]; then
  echo "=== gym: reusing the running Gym at $GYM_HEAD_IP"
else
  GYM_OUT=$(bash $SWE/launch_gym.sh ${GH[0]} "$(IFS=,; echo "${GH[*]:1}")" $R/logs/gym-$RUN_ID)
  echo "$GYM_OUT"; GYM_HEAD_IP=$(tail -1 <<<"$GYM_OUT")
fi
echo "=== ray $(date -u)"
HEAD=$(head -1 <<<"$NODES")
for try in 1 2 3; do
  on_hosts $ALL bash $S/ray_cluster.sh $HEAD
  sleep 30
  ngpu=$(srun --overlap -N1 -n1 -w $HEAD docker exec ${CNAME} python3 -c \
    "import ray; ray.init(address='auto', logging_level='ERROR'); print(int(ray.cluster_resources().get('GPU', 0)))" 2>/dev/null </dev/null | tail -1)
  echo "=== ray GPUs=$ngpu (try $try)"
  [ "$ngpu" = "$((8 * NN))" ] && break
done

# The base-model eval (eval 0, before training) is only needed once per run.
SKIP_BASE=${SKIP_EVAL_BEFORE_TRAIN:-0}
[ -f $TTT/evals.tsv ] && awk '$2 == 0' $TTT/evals.tsv | grep -q . && SKIP_BASE=1
# Spur returns a step's output only when the step ends: run_397b.sh tees the live log that the watcher reads.
LOG=$R/logs/run397-$RUN_ID-ttt.live.log
[ -f $TTT/run_start ] || date -u +%s > $TTT/run_start
echo "=== train $(date -u) head=$HEAD log=$LOG skip_base_eval=$SKIP_BASE"
echo "$(date -u +%s) $job $RUN_ID $LOG" >> $TTT/segments.tsv

# Watcher: "eval N: {...'eval/swe_val-pass@4': np.float64(X)...}" -> evals.tsv (unix time, step, pass@4, job).
watch_evals() {
  while sleep 60; do
    sed 's/\x1b\[[0-9;]*m//g' $LOG 2>/dev/null |
      sed -nE "s/.*\[([0-9-]+ [0-9:]+)[.0-9]* rollout_executor\] metrics\.py:[0-9]+ - eval ([0-9]+): .*swe_val-pass@4': np\.float64\(([0-9.]+)\).*/\1|\2|\3/p" |
      while IFS='|' read -r ts rid p4; do
        # "eval 0" is the base model (rollout 0 is never on the eval schedule); eval N follows step N+1
        if [ "$rid" = 0 ]; then step=0; else step=$((rid + 1)); fi
        key="$LOG $rid"
        grep -qxF "$key" $TTT/seen 2>/dev/null && continue
        echo "$key" >> $TTT/seen
        echo "$(date -u -d "$ts UTC" +%s) $step $p4 $job" | tee -a $TTT/evals.tsv
        if [ $step != 0 ] && awk -v p=$p4 -v t=${TARGET:-0.69} 'BEGIN{exit !(p >= t)}'; then
          echo "target reached: step $step pass@4 $p4 at $ts UTC (job $job)" > $TTT/DONE
          srun --overlap -N1 -n1 -w $HEAD bash -c "unset ROCR_VISIBLE_DEVICES; docker exec ${CNAME} python3 -c \
            \"from ray.job_submission import JobSubmissionClient as C; c=C('http://127.0.0.1:8265'); \
            [c.stop_job(j.submission_id) for j in c.list_jobs() if j.status == 'RUNNING']\"" </dev/null
        fi
      done
  done
}
watch_evals &
WATCH_PID=$!
# This user's task count (threads included) on the first and last Gym nodes.
watch_nproc() {
  while sleep 600; do
    for h in ${GH[0]} ${GH[-1]}; do
      n=$(timeout 60 srun --overlap -N1 -n1 -w $h bash -c 'ps -L -u $(id -u) --no-headers | wc -l' 2>/dev/null </dev/null | tail -1)
      echo "$(date -u +%s) $h ${n:-AT_LIMIT} $job"
    done >> $TTT/nproc.tsv
  done
}
watch_nproc &
NPROC_PID=$!

# WS_DEBUG=1: weight-sync debug records (run_397b.sh MILES_WS_DEBUG_DIR) and, per rollout node, its kernel log when
# readable and GPU ECC counters every 5 min, into the same directory.
WS_DEBUG_ENV=()
DMESG_PIDS=()
if [ "${WS_DEBUG:-0}" = 1 ]; then
  WSD=$R/logs/wsdebug-$RUN_ID
  mkdir -p $WSD
  WS_DEBUG_ENV=(-e MILES_WS_DEBUG_DIR=$WSD)
  for h in ${ROLLOUT_HOSTS//,/ }; do
    srun --overlap -N1 -n1 -w $h bash -c \
      'f='$WSD'/dmesg.$(hostname).log; dmesg -T -w >> $f 2>&1 &
       while :; do echo "=== $(date -u +%FT%TZ)"; timeout 120 amd-smi metric --ecc 2>&1; sleep 300; done \
         >> '$WSD'/ecc.$(hostname).log' </dev/null >/dev/null 2>&1 &
    DMESG_PIDS+=($!)
  done
fi
SGLANG_LOG_ENV=()
SGLANG_LOG_DIR=${SGLANG_LOG_DIR-$R/logs/sglang-$RUN_ID}
[ -n "$SGLANG_LOG_DIR" ] && SGLANG_LOG_ENV=(-e MILES_SGLANG_LOG_DIR=$SGLANG_LOG_DIR -e SGLANG_ENABLE_METRICS_DEVICE_TIMER=1)
echo "=== sglang logs ${SGLANG_LOG_DIR:-none}"
srun --overlap -N1 -n1 -w $HEAD docker exec "${WS_DEBUG_ENV[@]}" "${SGLANG_LOG_ENV[@]}" -e DATA=swe -e ROUTER=${ROUTER:-infera} -e NUM_ROLLOUT=${NUM_ROLLOUT:-20} \
  -e ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-32} \
  -e MILES_SESSION_REQUEST_TIMEOUT=${MILES_SESSION_REQUEST_TIMEOUT:-600} \
  -e SGLANG_LOCAL_WEIGHTS=0 -e RUN_TAG=$RUN_ID-ttt -e CKPT_DIR=$TTT/ckpt -e SAVE_INTERVAL=${SAVE_INTERVAL:-2} \
  -e NEMO_GYM_URL=http://$GYM_HEAD_IP:12000 -e SESSION_WORKERS=${SESSION_WORKERS:-32} \
  -e SWE_EVAL_DATA=${SWE_EVAL_DATA-$R/data/swe/r2e_easy_val_miles.jsonl} -e EVAL_N=4 -e EVAL_INTERVAL=${EVAL_INTERVAL:-1000} \
  -e EVAL_FROM_STEP=${EVAL_FROM_STEP:-10} -e SKIP_EVAL_BEFORE_TRAIN=$SKIP_BASE \
  -e TRAIN_NODES=$TRAIN_NODES -e ROLLOUT_NODES=$ROLLOUT_NODES \
  -e SGLANG_MEM_FRACTION=${SGLANG_MEM_FRACTION:-0.75} -e ASYNC_MAX_CONCURRENT_SAMPLES=${ASYNC_MAX_CONCURRENT_SAMPLES:-} \
  -e PP_LAST_LAYERS=${PP_LAST_LAYERS:-} -e PERMUTE_FUSION=${PERMUTE_FUSION:-1} -e CUDA_GRAPH_BS=${CUDA_GRAPH_BS:-256} \
  ${CPU_ADAM:+-e CPU_ADAM=$CPU_ADAM} ${RECOMPUTE:+-e RECOMPUTE=$RECOMPUTE} \
  ${PREFILL_GRAPH:+-e PREFILL_GRAPH=$PREFILL_GRAPH} ${PREFILL_DECODE_INTERVAL:+-e PREFILL_DECODE_INTERVAL=$PREFILL_DECODE_INTERVAL} \
  ${PP_SIZE:+-e PP_SIZE=$PP_SIZE} ${PP_FIRST_LAYERS:+-e PP_FIRST_LAYERS=$PP_FIRST_LAYERS} \
  ${PP_LAYOUT:+-e PP_LAYOUT=$PP_LAYOUT} ${MILES_RECOMPUTE_LAYERS_BY_STAGE:+-e MILES_RECOMPUTE_LAYERS_BY_STAGE=$MILES_RECOMPUTE_LAYERS_BY_STAGE} \
  ${ADAM_STATE_OFFLOAD:+-e ADAM_STATE_OFFLOAD=$ADAM_STATE_OFFLOAD} \
  ${MILES_CLEAR_MEMORY_AFTER_TRAIN:+-e MILES_CLEAR_MEMORY_AFTER_TRAIN=$MILES_CLEAR_MEMORY_AFTER_TRAIN} \
  ${MILES_LOG_PEAK_MEMORY:+-e MILES_LOG_PEAK_MEMORY=$MILES_LOG_PEAK_MEMORY} \
  ${MXFP8_EXPERTS:+-e MXFP8_EXPERTS=$MXFP8_EXPERTS} ${MXFP8_SEND:+-e MXFP8_SEND=$MXFP8_SEND} \
  ${SKIP_LOGPROB_PASS:+-e SKIP_LOGPROB_PASS=$SKIP_LOGPROB_PASS} ${MILES_LOG_STEP_DETAIL:+-e MILES_LOG_STEP_DETAIL=$MILES_LOG_STEP_DETAIL} \
  ${MILES_LAZY_PROMPT_DATA:+-e MILES_LAZY_PROMPT_DATA=$MILES_LAZY_PROMPT_DATA} ${MILES_DRAIN_DURING_SYNC:+-e MILES_DRAIN_DURING_SYNC=$MILES_DRAIN_DURING_SYNC} \
  ${ROUTED_EXPERTS_ZSTD:+-e ROUTED_EXPERTS_ZSTD=$ROUTED_EXPERTS_ZSTD} ${MILES_SYNTHETIC_WARMUP:+-e MILES_SYNTHETIC_WARMUP=$MILES_SYNTHETIC_WARMUP} \
  ${MILES_PIN_ROLLOUT_EXECUTOR_IP:+-e MILES_PIN_ROLLOUT_EXECUTOR_IP=$MILES_PIN_ROLLOUT_EXECUTOR_IP} \
  ${MILES_CP_RELAYOUT_A2A:+-e MILES_CP_RELAYOUT_A2A=$MILES_CP_RELAYOUT_A2A} \
  ${MILES_PREFETCH_BATCH_IPS:+-e MILES_PREFETCH_BATCH_IPS=$MILES_PREFETCH_BATCH_IPS} \
  ${MILES_SYNC_BENCH:+-e MILES_SYNC_BENCH=$MILES_SYNC_BENCH} ${MILES_MOONCAKE_NIC_PER_GPU:+-e MILES_MOONCAKE_NIC_PER_GPU=$MILES_MOONCAKE_NIC_PER_GPU} \
  ${WEIGHT_TRANSFER_MODE:+-e WEIGHT_TRANSFER_MODE=$WEIGHT_TRANSFER_MODE} ${P2P_CHECKSUM:+-e P2P_CHECKSUM=$P2P_CHECKSUM} \
  ${PROFILE:+-e PROFILE=$PROFILE -e PROFILE_RANKS=${PROFILE_RANKS:-0} -e PROFILE_STEP_START=${PROFILE_STEP_START:-1} -e PROFILE_STEP_END=${PROFILE_STEP_END:-4} -e PROFILE_VERBOSE=${PROFILE_VERBOSE:-1}} \
  ${EXPERT_DUMP_SYNCS:+-e MILES_EXPERT_DUMP_DIR=$TTT/expert-dump -e MILES_EXPERT_DUMP_SYNCS=$EXPERT_DUMP_SYNCS -e MILES_EXPERT_DUMP_LAYERS=$EXPERT_DUMP_LAYERS} \
  ${CNAME} bash $S/run_397b.sh > $R/logs/run397-$RUN_ID-ttt.srun.log 2>&1 </dev/null
rc=$?
sleep 70   # one more watcher pass over the final evals
kill $WATCH_PID $NPROC_PID "${DMESG_PIDS[@]}" 2>/dev/null
echo "=== train exit=$rc $(date -u)"
if [ ! -f $TTT/DONE ] && [ $rc = 0 ]; then
  echo "all ${NUM_ROLLOUT:-20} steps done without reaching ${TARGET:-0.69} (job $job, $(date -u))" > $TTT/DONE
fi
# SAVE_WORKER_LOGS=0 skips this: each node's trainer worker logs go to logs/<run>-node-logs/<host>/ first, from steps
# of this job (a separate srun from a terminal can be refused while the run's steps hold the node).
[ "${SAVE_WORKER_LOGS:-1}" = 1 ] && on_hosts $ALL bash $S/save_worker_logs.sh $R/logs/$RUN_ID-node-logs ${CNAME} 2>&1 | grep -v dispatched
on_hosts $ALL bash -c "docker rm -f ${CNAME} >/dev/null 2>&1; true"
echo "=== end $(date -u) done=$(cat $TTT/DONE 2>/dev/null)"
