#!/bin/bash
# Primus-SaFE entrypoint of the 397B time-to-target run, one copy per pod of a PyTorchJob (1 master + N-1 workers,
# whole vk-mi355x nodes, host network, Docker in Pod). It does what ttt397.sbatch, start_container.sh,
# ray_cluster.sh and launch_gym.sh do under Slurm, inside the pod:
#   every rank: the run environment, a Miles Ray node;
#   rank 0: Ray head, run_397b.sh and the eval watcher (TTT_DIR/evals.tsv, DONE), as on the first Slurm node;
#   rank 1: NeMo Gym head (start_gym.sh); ranks 2..N-1: Gym Ray workers (gym_worker.sh). Sandboxes run through the
#   pod's Docker endpoint from task images that prep_safe.sh converted (sif_load.sh).
# Pods meet through RUNDIR on NFS, since external pods are not guaranteed cluster DNS. Rank 0 writes END when it
# exits; the others then exit 0, so the PyTorchJob ends with the master's exit code.
# SAFE_SMOKE=1: probes, a cross-node all-reduce (smoke_allreduce.py) and a sandbox-shaped docker run, then Ray and Gym
# come up and rank 0 exits 0 instead of starting run_397b.sh.
# env: SAFE_NNODES (pod count), CRUSOE_SCRIPTS (this checkout's mlperf_rl_crusoe), and ttt397.sbatch's TTT_DIR,
#      TARGET, NUM_ROLLOUT, ROLLOUT_BATCH_SIZE, EVAL_INTERVAL, EVAL_FROM_STEP, SKIP_EVAL_BEFORE_TRAIN, SAVE_INTERVAL,
#      ROUTER, TRAIN_NODES, PP_LAST_LAYERS, PERMUTE_FUSION, CUDA_GRAPH_BS, GYM_CONCURRENCY, SESSION_WORKERS,
#      CLEAN_OH_SESSIONS, WS_DEBUG; SAFE_NO_GYM=1 skips Gym.
set -uo pipefail
ulimit -Su "$(ulimit -Hu)" 2>/dev/null || true
S=${CRUSOE_SCRIPTS:?set CRUSOE_SCRIPTS to the checkout's examples/primus/mlperf_rl_crusoe}
R=/shared_nfs/yuankach/mlperf-rl
ME=${PET_NODE_RANK:-${RANK:?no RANK from the PyTorchJob}}
NN=${SAFE_NNODES:-${PET_NNODES:-${WORLD_SIZE:?}}}
RUN_ID=${RUN_ID:-${WORKLOAD_ID:?}-d${DISPATCH_COUNT:-1}}
RUNDIR=$R/safe-runs/$RUN_ID
mkdir -p $RUNDIR $R/logs
exec > >(tee -a $R/logs/safe-$RUN_ID-rank$ME.log) 2>&1
# Rank 0 writes END however it exits, also on an early failure, so the other pods never wait for it.
end_run() {
  touch $RUNDIR/END
  if [ "${SAFE_NO_GYM:-0}" != 1 ] && [ -s $RUNDIR/gym_head ]; then
    for i in $(seq 1 90); do [ -f $RUNDIR/gym_chown_done ] && break; sleep 10; done
  fi
}
[ "$ME" = 0 ] && trap end_run EXIT
# wait_for <file>: until it exists, or exit 0 once rank 0 has ended the run.
wait_for() { until [ -s "$1" ]; do [ -f $RUNDIR/END ] && { echo "=== rank 0 ended the run"; exit 0; }; sleep 5; done; }
# The PyTorchJob's rendezvous variables would reach every Ray worker through the raylets; Miles sets its own.
unset RANK WORLD_SIZE MASTER_ADDR MASTER_PORT LOCAL_RANK $(compgen -e | grep '^PET_')
# SaFE's pod template sets its own NCCL/HSA values (NCCL_IB_TIMEOUT=23, NCCL_IB_GID_INDEX=3, HSA_ENABLE_SDMA=1, ...).
# Start from the image's own values instead, as the Slurm container does; env.sh and run_397b.sh add the rest.
for v in $(compgen -e | grep -E '^(NCCL|RCCL|HSA|HIP|GLOO)_'); do unset "$v"; done
[ -f $R/safe/baseline-env.sh ] || { echo "=== missing $R/safe/baseline-env.sh: run prep_safe.sbatch"; exit 1; }
. $R/safe/baseline-env.sh
export LOCAL_ROOT=/tmp/mlperf-local
source $S/env.sh
mkdir -p $LOCAL_ROOT/triton_cache $LOCAL_ROOT/primus
echo "=== rank $ME/$NN run $RUN_ID host $(hostname -s) $(date -u)" \
  "miles $(git -c safe.directory='*' -C $MILES_DIR rev-parse --short HEAD 2>/dev/null)"

# Former start_container.sh: environment, Primus-Turbo wheel, patches, the host's ionic library over the image's.
export PYTHONPATH=${MILES_DIR}:${MEGATRON_DIR}:${PRIMUS_DIR}:${SGLANG_DIR}
export PRIMUS_PATH=${PRIMUS_DIR} PRIMUS_WORKSPACE=${LOCAL_ROOT}/primus TRITON_CACHE_DIR=${LOCAL_ROOT}/triton_cache
export HF_HOME=${ROOT}/hf_home TURBO_PYTHONPATH=${TURBO_PYTHONPATH:-}
export PATH=$R/work/tools/docker-cli:$PATH
python3 --version
pip install -q --no-deps "$(ls ${ROOT}/wheels/primus_turbo-*.whl | tail -1)" 2>&1 | tail -1
python3 $S/patches/fla_autotune_nb.py
python3 $S/patches/sglang_update_traceback.py
HOST_IONIC=$(ls $R/safe/host-libs/libionic.so.1.* 2>/dev/null | sort -V | tail -1)
IMG_IONIC=$(readlink -f /usr/lib/x86_64-linux-gnu/libionic.so.1 2>/dev/null)
if [ -n "$HOST_IONIC" ] && [ -f "$IMG_IONIC" ] && cp -f "$HOST_IONIC" "$IMG_IONIC"; then
  echo "ionic: $HOST_IONIC over $IMG_IONIC"
else
  echo "=== ionic: no host copy (${HOST_IONIC:-none}) or no image library (${IMG_IONIC:-none})"; exit 1
fi
python3 -c 'import miles, primus, primus_turbo; print("imports ok")' || exit 1

# Rendezvous: "ip host rank" per pod. Miles gives the trainer the GPUs of the lowest Ray node IPs (placement_group.py).
MY_IP=$(ip -4 -o addr show ${SOCKET_IFNAME} | awk '{split($4,a,"/"); print a[1]; exit}')
[ -n "$MY_IP" ] || { echo "=== no IPv4 address on ${SOCKET_IFNAME}"; ip -4 -o addr; exit 1; }
echo "$MY_IP $(hostname -s) $ME" > $RUNDIR/node.$ME
for i in $(seq 1 720); do
  [ "$(ls $RUNDIR/node.* 2>/dev/null | wc -l)" -ge "$NN" ] && break
  [ -f $RUNDIR/END ] && { echo "=== rank 0 ended the run"; exit 0; }
  sleep 5
done
[ "$(ls $RUNDIR/node.* | wc -l)" -ge "$NN" ] || { echo "=== $(ls $RUNDIR/node.* | wc -l)/$NN pods after 1 h"; exit 1; }
export NODE_IPS="$(cat $RUNDIR/node.* | awk '{print $1, $2}' | sort -V)"
HEAD_IP=$(awk '{print $1}' $RUNDIR/node.0)
echo "$NODE_IPS"
G=$R/work/gym-ref
OHS=$G/responses_api_agents/swe_agents/swe_openhands_setup

if [ "${SAFE_SMOKE:-0}" = 1 ]; then
  echo "=== probes"
  ulimit -a | grep -E 'locked|open files|processes'
  echo "pids.max $(cat /sys/fs/cgroup/pids.max 2>/dev/null)"
  echo "rdma $(ls /sys/class/infiniband 2>/dev/null | tr '\n' ' ')/ /dev/infiniband: $(ls /dev/infiniband 2>/dev/null | wc -l) entries"
  amd-smi list 2>&1 | grep -c '^GPU' | sed 's/^/amd-smi GPUs /'
  echo "DOCKER_HOST=${DOCKER_HOST:-unset}"; docker version --format 'docker client {{.Client.Version}} server {{.Server.Version}}'
  timeout 20 curl -sS -o /dev/null -w 'pypi %{http_code}\n' https://pypi.org/simple/pip/ || echo "pypi unreachable"
  echo "nccl/hsa env: $(compgen -e | grep -E '^(NCCL|RCCL|HSA)_' | tr '\n' ' ')"
  NCCL_SOCKET_IFNAME=$SOCKET_IFNAME GLOO_SOCKET_IFNAME=$SOCKET_IFNAME NCCL_IB_HCA=$IB_HCA NCCL_IB_GID_INDEX=$IB_GID_INDEX \
  NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET NCCL_DEBUG_FILE=$RUNDIR/nccl.%h.%p.log \
    torchrun --nnodes $NN --node-rank $ME --nproc-per-node 8 --master-addr $HEAD_IP --master-port 29511 \
    $S/safe/smoke_allreduce.py || { echo "=== smoke FAILED: all_reduce"; exit 1; }
  echo "NET/IB lines in this node's RCCL logs: $(cat $RUNDIR/nccl.$(hostname -s)*.log 2>/dev/null | grep -c 'NET/IB')"
  if [ "$ME" -ge 1 ]; then
    T=$(cat $R/safe/smoke-task)
    t0=$(date +%s); bash $S/safe/sif_load.sh smoke "$T" || { echo "=== smoke FAILED: docker load of $T"; exit 1; }
    echo "docker load $(( $(date +%s) - t0 )) s"
    docker run --rm --init --network host --memory 32768m -v $OHS:/openhands_setup:ro -v $RUNDIR:/x "$T" \
      bash -c 'for f in /.singularity.d/env/*.sh; do [ -r "$f" ] && . "$f"; done; python --version; touch /x/sandbox.'"$(hostname -s)" \
      && [ -f $RUNDIR/sandbox.$(hostname -s) ] || { echo "=== smoke FAILED: sandbox run"; exit 1; }
    echo "=== sandbox OK on $(hostname -s): $(stat -c '%U:%G' $RUNDIR/sandbox.$(hostname -s))"
  fi
fi

# NeMo Gym on ranks 1..N-1, sized as launch_gym.sh does: GYM_CONCURRENCY episodes over the Gym nodes.
NG=$(( NN - 1 )); CONC=${GYM_CONCURRENCY:-512}; CPUS=$(( (CONC + 10 * NG - 1) / (10 * NG) + 1 ))
export SAFE_POD=1 DOCKER_PREPARE=${DOCKER_PREPARE:-$S/safe/sif_load.sh}
if [ "${SAFE_NO_GYM:-0}" != 1 ] && [ "$ME" -ge 1 ]; then
  if [ "$ME" = 1 ]; then
    # CLEAN_OH_SESSIONS=1: drop stale OpenHands sessions, which slow every episode start. Only those older than 6 h:
    # a Slurm run may share this Gym checkout, and an episode ends within its 1800 s timeout.
    if [ "${CLEAN_OH_SESSIONS:-0}" = 1 ]; then
      OH=$OHS/OpenHands/.eval_sessions
      echo "OpenHands sessions before: $(find $OH -mindepth 2 -maxdepth 2 | wc -l)"
      find $OH -mindepth 2 -maxdepth 2 -mmin +360 -exec rm -rf {} +
      echo "after: $(find $OH -mindepth 2 -maxdepth 2 | wc -l)"
    fi
    hostname -I | awk '{print $1}' > $RUNDIR/gym_head
    GYM_RAY_CPUS=$CPUS GYM_CONCURRENCY=$CONC bash $S/swe/start_gym.sh > $R/logs/gym-$RUN_ID.log 2>&1 &
  else
    wait_for $RUNDIR/gym_head
    GYM_HEAD=$(cat $RUNDIR/gym_head) GYM_WORKER_CPUS=$CPUS \
      bash $S/swe/gym_worker.sh > $R/logs/gym-$RUN_ID-worker-$(hostname -s).log 2>&1 &
  fi
fi

# Miles Ray (former ray_cluster.sh; clean_inside.sh is not needed in a fresh pod and would kill Gym's Ray).
if [ "$ME" = 0 ]; then
  ray start --head --node-ip-address $MY_IP --port 6379 --num-gpus 8 --disable-usage-stats >/dev/null || exit 1
  echo "$MY_IP" > $RUNDIR/ray_head
else
  wait_for $RUNDIR/ray_head
  sleep 10
  ray start --address $HEAD_IP:6379 --node-ip-address $MY_IP --num-gpus 8 --disable-usage-stats >/dev/null || exit 1
  # Stay up until rank 0 ends the run; leave if the head is unreachable for 10 min.
  miss=0
  while [ ! -f $RUNDIR/END ]; do
    sleep 30
    if timeout 5 bash -c "exec 3<>/dev/tcp/$HEAD_IP/6379" 2>/dev/null; then miss=0; else miss=$((miss + 1)); fi
    [ $miss -ge 20 ] && { echo "=== Ray head unreachable for 10 min, exiting"; exit 1; }
  done
  # Gym runs as root here, unlike on the Slurm hosts: hand what this run wrote in the shared Gym checkout back to its
  # owner, so that host-side Gym runs can still clean it up.
  if [ "$ME" = 1 ] && [ "${SAFE_NO_GYM:-0}" != 1 ]; then
    timeout 900 find $G -path $G/.venv -prune -o -user 0 -newer $RUNDIR/node.1 -print0 \
      | xargs -0 -r chown -h "$(stat -c %u:%g $R)"
    touch $RUNDIR/gym_chown_done
  fi
  echo "=== rank $ME done $(date -u)"
  exit 0
fi

# Rank 0 only: what ttt397.sbatch does on the first node.
for try in $(seq 1 20); do
  ngpu=$(python3 -c "import ray; ray.init(address='auto', logging_level='ERROR'); print(int(ray.cluster_resources().get('GPU', 0)))" 2>/dev/null | tail -1)
  [ "$ngpu" = "$((8 * NN))" ] && break; sleep 15
done
echo "=== ray GPUs=$ngpu"; [ "$ngpu" = "$((8 * NN))" ] || exit 1
GYM_HEAD_IP=""
if [ "${SAFE_NO_GYM:-0}" != 1 ]; then
  for i in $(seq 1 360); do [ -s $RUNDIR/gym_head ] && break; sleep 5; done
  [ -s $RUNDIR/gym_head ] || { echo "=== rank 1 did not start Gym within 30 min"; exit 1; }
  GYM_HEAD_IP=$(cat $RUNDIR/gym_head)
  for i in $(seq 1 180); do grep -q "All 3 / 3 servers ready" $R/logs/gym-$RUN_ID.log 2>/dev/null && break; sleep 10; done
  grep -q "All 3 / 3 servers ready" $R/logs/gym-$RUN_ID.log || { echo "=== Gym servers not ready after 30 min"; exit 1; }
  echo "=== gym ready at $GYM_HEAD_IP"
fi
if [ "${SAFE_SMOKE:-0}" = 1 ]; then
  sleep 60   # let the Gym workers join, for the Ray node count below
  echo "gym ray nodes: $(timeout 60 $G/.venv/bin/ray status --address $GYM_HEAD_IP:6390 2>/dev/null | grep -c ' node_')/$NG"
  echo "=== smoke OK: $ngpu Ray GPUs, Gym ready; all_reduce and sandbox lines are in the rank logs"
  exit 0
fi

TTT=${TTT_DIR:-$R/ttt/safe-infera-gbs512}; mkdir -p $TTT
[ -f $TTT/DONE ] && { echo "=== $TTT/DONE exists: $(cat $TTT/DONE)"; exit 0; }
# The base-model eval (eval 0, before training) is only needed once per run.
SKIP_BASE=${SKIP_EVAL_BEFORE_TRAIN:-0}
[ -f $TTT/evals.tsv ] && awk '$2 == 0' $TTT/evals.tsv | grep -q . && SKIP_BASE=1
LOG=$R/logs/run397-$RUN_ID-ttt.live.log
[ -f $TTT/run_start ] || date -u +%s > $TTT/run_start
echo "=== train $(date -u) head=$MY_IP log=$LOG skip_base_eval=$SKIP_BASE"
echo "$(date -u +%s) ${WORKLOAD_ID:-} $RUN_ID $LOG" >> $TTT/segments.tsv

# Watcher, as in ttt397.sbatch: "eval N: {...'eval/swe_val-pass@4': np.float64(X)...}" -> evals.tsv
# (unix time, step, pass@4, run); once pass@4 >= TARGET it writes DONE and stops the Ray job.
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
        echo "$(date -u -d "$ts UTC" +%s) $step $p4 $RUN_ID" | tee -a $TTT/evals.tsv
        if [ $step != 0 ] && awk -v p=$p4 -v t=${TARGET:-0.69} 'BEGIN{exit !(p >= t)}'; then
          echo "target reached: step $step pass@4 $p4 at $ts UTC (run $RUN_ID)" > $TTT/DONE
          python3 -c "from ray.job_submission import JobSubmissionClient as C; c=C('http://127.0.0.1:8265'); \
            [c.stop_job(j.submission_id) for j in c.list_jobs() if j.status == 'RUNNING']"
        fi
      done
  done
}
watch_evals &
WATCH_PID=$!
WS_DEBUG_DIR=""
[ "${WS_DEBUG:-0}" = 1 ] && { WS_DEBUG_DIR=$R/logs/wsdebug-$RUN_ID; mkdir -p $WS_DEBUG_DIR; }
TRAIN_NODES=${TRAIN_NODES:-4}
MILES_WS_DEBUG_DIR=$WS_DEBUG_DIR DATA=swe ROUTER=${ROUTER:-infera} NUM_ROLLOUT=${NUM_ROLLOUT:-20} \
ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-32} MILES_SESSION_REQUEST_TIMEOUT=${MILES_SESSION_REQUEST_TIMEOUT:-600} \
SGLANG_LOCAL_WEIGHTS=0 RUN_TAG=$RUN_ID-ttt CKPT_DIR=$TTT/ckpt SAVE_INTERVAL=${SAVE_INTERVAL:-2} \
NEMO_GYM_URL=http://$GYM_HEAD_IP:12000 SESSION_WORKERS=${SESSION_WORKERS:-32} \
SWE_EVAL_DATA=$R/data/swe/r2e_easy_val_miles.jsonl EVAL_N=4 EVAL_INTERVAL=${EVAL_INTERVAL:-1000} \
EVAL_FROM_STEP=${EVAL_FROM_STEP:-10} SKIP_EVAL_BEFORE_TRAIN=$SKIP_BASE \
TRAIN_NODES=$TRAIN_NODES ROLLOUT_NODES=$(( NN - TRAIN_NODES )) \
SGLANG_MEM_FRACTION=${SGLANG_MEM_FRACTION:-0.75} ASYNC_MAX_CONCURRENT_SAMPLES=${ASYNC_MAX_CONCURRENT_SAMPLES:-} \
PP_LAST_LAYERS=${PP_LAST_LAYERS:-} PERMUTE_FUSION=${PERMUTE_FUSION:-1} CUDA_GRAPH_BS=${CUDA_GRAPH_BS:-64} \
  bash $S/run_397b.sh > $R/logs/run397-$RUN_ID-ttt.srun.log 2>&1 </dev/null
rc=$?
sleep 70   # one more watcher pass over the final evals
kill $WATCH_PID 2>/dev/null
echo "=== train exit=$rc $(date -u)"
if [ ! -f $TTT/DONE ] && [ $rc = 0 ]; then
  echo "all ${NUM_ROLLOUT:-20} steps done without reaching ${TARGET:-0.69} (run $RUN_ID, $(date -u))" > $TTT/DONE
fi
echo "=== end $(date -u) done=$(cat $TTT/DONE 2>/dev/null)"
exit $rc
