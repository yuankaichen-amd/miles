#!/bin/bash
#SBATCH --job-name=mlperf-ttt-397b
#SBATCH --partition=amd-arad-burst
#SBATCH --account=amd-rccl-guest
#SBATCH --qos=low
#SBATCH --nodes=16
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:mi300x:8
#SBATCH --exclusive
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
# Use the nodes' own resource limits, not the submitting shell's (2000/4000 processes on the login node), which
# Gym's host-side episodes outgrow.
#SBATCH --propagate=NONE
#SBATCH --output=/shared_inference/yuankach/mlperf-rl/logs/ttt-%j.out
# MLPerf time-to-target for the 397B SWE task, TRAIN_NODES (8) trainer nodes and the rest of the allocation
# (sbatch -N) as rollout nodes, spread over chained 4h jobs.
#   Each job submits its successor (afterany), resumes from the latest weights-only checkpoint in TTT_DIR/ckpt, and
#   runs run_397b.sh with the validation eval (pass@4 over 251 tasks x 4). A watcher in this script appends every
#   eval to TTT_DIR/evals.tsv and, once pass@4 >= TARGET, writes TTT_DIR/DONE and stops the run; DONE ends the chain.
#   Eval cadence: base model (step 0), every EVAL_INTERVAL steps, and every step from EVAL_FROM_STEP. MLPerf starts
#   evaluating at step ceil(2.5 + 3840/GBS): 10 at GBS 512 (32 prompts x 16), 18 at GBS 256. NUM_ROLLOUT caps the run.
# env: TTT_DIR, TARGET (0.69), ROLLOUT_BATCH_SIZE (32 prompts), NUM_ROLLOUT (20), EVAL_INTERVAL (1000, i.e. none),
#      EVAL_FROM_STEP (10), SAVE_INTERVAL (2),
#      ROUTER (infera), MAX_CHAIN (10), WATCH_NODES (hosts to report on),
#      PD (0), PD_PREFILL_ENGINES (6), PD_PAUSE_MODE (in_place), PD_TRANSFER_BACKEND (mooncake),
#      PD_PREFILL_MEM_FRACTION (0.75), PD_PREFILL_MAMBA_RATIO (0.3), INFERA_ROUTERS (4 with PD=1): see run_397b.sh,
#      SCRIPTS_DIR ($R/scripts), MILES_DIR, INFERA_DIR: the scripts and checkouts to run.
#      TRAIN_LAYOUT, TRAIN_NCCL_CHANNELS: see run_397b.sh. TRAIN_PROF=1: per-rank trainer phase times and memory
#      peaks into TTT_DIR/trainer-prof-<job>-r<restart>/.
ulimit -Su $(ulimit -Hu)
R=/shared_inference/yuankach/mlperf-rl
S=${SCRIPTS_DIR:-$R/scripts}
job=$SLURM_JOB_ID
TTT=${TTT_DIR:-$R/ttt/infera-gbs512}
mkdir -p $TTT
NODES=$(scontrol show hostnames "$SLURM_JOB_NODELIST")
echo "=== start $(date -u) job=$job restart=${SLURM_RESTART_COUNT:-0} ttt=$TTT"; echo $NODES
[ -f $TTT/DONE ] && { echo "=== $TTT/DONE exists: $(cat $TTT/DONE)"; exit 0; }
if [ ! -f $TTT/chain-$job ] && [ "$(ls $TTT/chain-* 2>/dev/null | wc -l)" -lt "${MAX_CHAIN:-10}" ]; then
  touch $TTT/chain-$job
  sbatch --dependency=afterany:$job --nodes=$SLURM_NNODES --export=ALL $S/ttt397.sbatch
fi
for h in ${WATCH_NODES:-useocpm2m-097-028 useocpm2m-097-038 useocpm2m-097-041}; do
  grep -qx $h <<<"$NODES" && echo "=== watched node $h is in this allocation"
done

# The container name must follow this job, also when the submitting shell exported a CNAME (env.sh).
export CNAME=mlperf_rl_$job
srun --ntasks-per-node=1 bash -c 'docker ps -aq --filter name=^mlperf_rl_ | xargs -r docker rm -f >/dev/null'
srun --ntasks-per-node=1 bash $S/start_container.sh
TRAIN_NODES=${TRAIN_NODES:-8}
ROLLOUT_NODES=$(( SLURM_NNODES - TRAIN_NODES ))
export ROLLOUT_HOSTS=$(for h in $NODES; do echo "$(getent ahostsv4 $h | awk 'NR==1{print $1}') $h"; done |
  sort -V | tail -$ROLLOUT_NODES | awk '{print $2}' | paste -sd,)
echo "=== rollout hosts $ROLLOUT_HOSTS"
SWE=${MILES_DIR:-$R/work/miles}/examples/primus/mlperf_rl_mi300/swe
# Gym episodes run on the host as this user; keep them off the Ray head, which serves the session server and router.
IFS=, read -r -a GH <<<"$(tail -n +2 <<<"$NODES" | paste -sd,)"
echo "=== gym $(date -u) on ${GH[*]}"
GYM_OUT=$(bash $SWE/launch_gym.sh ${GH[0]} "$(IFS=,; echo "${GH[*]:1}")" $R/logs/gym-$job-r${SLURM_RESTART_COUNT:-0})
echo "$GYM_OUT"; GYM_HEAD_IP=$(tail -1 <<<"$GYM_OUT")
echo "=== ray $(date -u)"
HEAD=$(head -1 <<<"$NODES")
for try in 1 2 3; do
  srun --ntasks-per-node=1 bash $S/ray_cluster.sh
  sleep 30
  ngpu=$(srun --overlap -N1 -n1 -w $HEAD docker exec mlperf_rl_$job python3 -c \
    "import ray; ray.init(address='auto', logging_level='ERROR'); print(int(ray.cluster_resources().get('GPU', 0)))" 2>/dev/null | tail -1)
  echo "=== ray GPUs=$ngpu (try $try)"
  [ "$ngpu" = "$((8 * SLURM_NNODES))" ] && break
done

# The base-model eval (eval 0, before training) is only needed once per run.
SKIP_BASE=${SKIP_EVAL_BEFORE_TRAIN:-0}
[ -f $TTT/evals.tsv ] && awk '$2 == 0' $TTT/evals.tsv | grep -q . && SKIP_BASE=1
LOG=$R/logs/ttt397-$job-r${SLURM_RESTART_COUNT:-0}.log
[ -f $TTT/run_start ] || date -u +%s > $TTT/run_start
echo "=== train $(date -u) head=$HEAD log=$LOG skip_base_eval=$SKIP_BASE"
echo "$(date -u +%s) $job ${SLURM_RESTART_COUNT:-0} $LOG" >> $TTT/segments.tsv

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
          srun --overlap -N1 -n1 -w $HEAD bash -c "unset ROCR_VISIBLE_DEVICES; docker exec mlperf_rl_$job python3 -c \
            \"from ray.job_submission import JobSubmissionClient as C; c=C('http://127.0.0.1:8265'); \
            [c.stop_job(j.submission_id) for j in c.list_jobs() if j.status == 'RUNNING']\""
        fi
      done
  done
}
watch_evals &
WATCH_PID=$!
# This user's task count (threads included) on three Gym nodes.
watch_nproc() {
  while sleep 600; do
    for h in ${GH[0]} ${GH[7]} ${GH[14]}; do
      n=$(timeout 60 srun --overlap -N1 -n1 -w $h bash -c 'ps -L -u $(id -u) --no-headers | wc -l' 2>/dev/null | tail -1)
      echo "$(date -u +%s) $h ${n:-AT_LIMIT} $job"
    done >> $TTT/nproc.tsv
  done
}
watch_nproc &
NPROC_PID=$!
# TTT_DIR/save_before_limit_min (N): create TTT_DIR/save_now N minutes before this job's time limit, so Miles saves
# once after the step in flight (run_397b.sh SAVE_TRIGGER). Covers the time limit, not preemptions.
rm -f $TTT/save_now
SAVE_TRIGGER_ENV=()
if [ -s $TTT/save_before_limit_min ]; then
  SAVE_TRIGGER_ENV=(-e SAVE_TRIGGER=$TTT/save_now)
  end=$(date -d "$(squeue -j $job -h -o %e)" +%s)
  ( sleep $(( end - $(cat $TTT/save_before_limit_min) * 60 - $(date +%s) )) && touch $TTT/save_now ) &
  TRIGGER_PID=$!
fi

# WS_DEBUG=1: weight-sync debug records (run_397b.sh MILES_WS_DEBUG_DIR) and, per rollout node, its kernel log when
# readable (dmesg_restrict=1 blocks it for users here), GPU ECC counters every 5 min, and the VRAM in use on each
# GPU every 50 ms (memsamp.py, vram.<host>.csv), into the same directory. WS_DEBUG_NCCL_INFO=1: see run_397b.sh.
WS_DEBUG_ENV=()
if [ "${WS_DEBUG:-0}" = 1 ]; then
  WSD=$R/logs/wsdebug-$job-r${SLURM_RESTART_COUNT:-0}
  mkdir -p $WSD
  WS_DEBUG_ENV=(-e MILES_WS_DEBUG_DIR=$WSD -e WS_DEBUG_NCCL_INFO=${WS_DEBUG_NCCL_INFO:-0}
    -e WS_DEBUG_FAULTHANDLER=${WS_DEBUG_FAULTHANDLER:-0})
  srun --overlap -N$ROLLOUT_NODES --ntasks-per-node=1 -w $ROLLOUT_HOSTS bash -c \
    'docker exec -d mlperf_rl_'$job' python3 '$S'/memsamp.py '$WSD'/vram.$(hostname).csv 0.05
     f='$WSD'/dmesg.$(hostname).log; dmesg -T -w >> $f 2>&1
     while :; do echo "=== $(date -u +%FT%TZ)"; timeout 120 amd-smi metric --ecc 2>&1; sleep 300; done \
       >> '$WSD'/ecc.$(hostname).log' &
  DMESG_PID=$!
fi
srun --overlap -N1 -n1 -w $HEAD docker exec "${WS_DEBUG_ENV[@]}" -e DATA=swe -e ROUTER=${ROUTER:-infera} -e NUM_ROLLOUT=${NUM_ROLLOUT:-20} \
  -e ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-32} \
  -e MILES_SESSION_REQUEST_TIMEOUT=${MILES_SESSION_REQUEST_TIMEOUT:-600} \
  -e SGLANG_LOCAL_WEIGHTS=0 -e RUN_TAG=$job-ttt -e CKPT_DIR=$TTT/ckpt -e SAVE_INTERVAL=${SAVE_INTERVAL:-2} \
  -e NEMO_GYM_URL=http://$GYM_HEAD_IP:12000 -e SESSION_WORKERS=${SESSION_WORKERS:-32} \
  -e SWE_EVAL_DATA=$R/data/swe/r2e_easy_val_miles.jsonl -e EVAL_N=4 -e EVAL_INTERVAL=${EVAL_INTERVAL:-1000} \
  -e EVAL_FROM_STEP=${EVAL_FROM_STEP:-10} -e SKIP_EVAL_BEFORE_TRAIN=$SKIP_BASE \
  -e TRAIN_NODES=$TRAIN_NODES -e ROLLOUT_NODES=$ROLLOUT_NODES "${SAVE_TRIGGER_ENV[@]}" \
  -e SGLANG_MEM_FRACTION=${SGLANG_MEM_FRACTION:-0.75} -e ASYNC_MAX_CONCURRENT_SAMPLES=${ASYNC_MAX_CONCURRENT_SAMPLES:-} \
  -e SCRIPTS_DIR=$S ${MILES_DIR:+-e MILES_DIR=$MILES_DIR} ${INFERA_DIR:+-e INFERA_DIR=$INFERA_DIR} \
  -e PD=${PD:-0} -e PD_PREFILL_ENGINES=${PD_PREFILL_ENGINES:-6} -e PD_PAUSE_MODE=${PD_PAUSE_MODE:-in_place} \
  -e PD_TRANSFER_BACKEND=${PD_TRANSFER_BACKEND:-mooncake} -e PD_PREFILL_MEM_FRACTION=${PD_PREFILL_MEM_FRACTION:-0.75} \
  -e PD_PREFILL_MAMBA_RATIO=${PD_PREFILL_MAMBA_RATIO:-0.3} ${INFERA_ROUTERS:+-e INFERA_ROUTERS=$INFERA_ROUTERS} \
  -e CPU_ADAM=${CPU_ADAM:-1} -e "MILES_EXTRA_ARGS=${MILES_EXTRA_ARGS:-}" \
  -e TRAIN_LAYOUT=${TRAIN_LAYOUT:-} -e TRAIN_NCCL_CHANNELS=${TRAIN_NCCL_CHANNELS:-32} \
  ${TRAIN_PROF:+-e TRAIN_PROF_DIR=$TTT/trainer-prof-$job-r${SLURM_RESTART_COUNT:-0}} \
  mlperf_rl_$job bash $S/run_397b.sh > $LOG 2>&1
rc=$?
sleep 70   # one more watcher pass over the final evals
kill $WATCH_PID $NPROC_PID ${TRIGGER_PID:-} ${DMESG_PID:-} 2>/dev/null
echo "=== train exit=$rc $(date -u)"
if [ ! -f $TTT/DONE ] && [ $rc = 0 ]; then
  echo "all ${NUM_ROLLOUT:-20} steps done without reaching ${TARGET:-0.69} (job $job, $(date -u))" > $TTT/DONE
fi
echo "=== end $(date -u) done=$(cat $TTT/DONE 2>/dev/null)"
