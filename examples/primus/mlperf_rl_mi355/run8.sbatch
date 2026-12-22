#!/bin/bash
#SBATCH --job-name=mlperf-rl-397b
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --time=24:00:00
#SBATCH --open-mode=append
#SBATCH --output=/shared_nfs/yuankach/mlperf-rl/logs/run8-%j.out
# Self-driving 4+4 pipeline (no login-node watcher): containers -> 397B slice staging on the trainer nodes (resumable)
# -> PP4xEP8 conversion (skipped once done) -> 8-node Ray -> run_397b.sh with Primus trainer + Infera router.
# amd-burst-qos cancels on preemption: with GUARD=1 a successor (afternotok) reruns this script, which resumes staging
# and skips a finished conversion.
# VARIANTS="a:K=V,K=V;b:K=V" runs run_397b.sh once per variant with that env (see the loop below).
# SGLANG_LOCAL_WEIGHTS=1 stages the full HF checkpoint to the rollout nodes' NVMe and has the engines load it instead
# of dummy weights; falls back to dummy load on failure.
# DATA=swe runs the MLPerf SWE task: the NeMo Gym head (start_gym.sh) on the first rollout node and Gym workers
# (gym_worker.sh) on the other rollout nodes host GYM_CONCURRENCY (default 256) concurrent episodes.
ulimit -Su $(ulimit -Hu)
source /shared_nfs/yuankach/mlperf-rl/scripts/env.sh
R=${ROOT}
job=$SLURM_JOB_ID
TRAIN_NODES=${TRAIN_NODES:-4}; ROLLOUT_NODES=${ROLLOUT_NODES:-$(( SLURM_NNODES - TRAIN_NODES ))}
echo "=== start $(date -u)"; scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd' '
guard_resubmit ${R}/scripts/run8.sbatch
srun --ntasks-per-node=1 bash $R/scripts/start_container.sh
up=$(srun --overlap --ntasks-per-node=1 bash -c "docker inspect -f '{{.State.Running}}' ${CNAME} 2>/dev/null" | grep -c true)
echo "=== containers up on $up/${SLURM_NNODES} nodes"
[ "$up" = "${SLURM_NNODES}" ] || { echo "=== container start failed"; exit 1; }
# Miles gives the trainer the GPUs of the lowest Ray node IPs and the rollout engines the rest (placement_group.py).
export NODE_IPS="$(job_node_ips)"; echo "$NODE_IPS"
BY_IP=$(awk '{print $2}' <<<"$NODE_IPS")
export TRAIN_HOSTS=$(head -${TRAIN_NODES} <<<"$BY_IP" | paste -sd,)
export ROLLOUT_HOSTS=$(tail -${ROLLOUT_NODES} <<<"$BY_IP" | paste -sd,)
echo "=== trainer ${TRAIN_HOSTS} rollout ${ROLLOUT_HOSTS}"
DIST=$R/models/Qwen3.5-397B-A17B_torch_dist
if [ ! -f $DIST/latest_checkpointed_iteration.txt ]; then
  export STAGE_NODES=${TRAIN_HOSTS}
  echo "=== stage $(date -u)"
  on_hosts $STAGE_NODES bash -c "LAYERS_PER_STAGE=$(( 60 / TRAIN_NODES )) P=8 bash $R/scripts/stage_397b_slice.sh"
  # CONVERT_TRIES="tag:K=V,K=V;...": RCCL settings to try in order; the first that converts is kept for the run.
  for t in $(echo "${CONVERT_TRIES:-base:;nopxn:NCCL_PXN_DISABLE=1}" | tr ';' ' '); do
    ctag=${t%%:*}; kvs=${t#*:}
    echo "=== convert $ctag ($kvs) $(date -u)"
    (for kv in ${kvs//,/ }; do export "$kv"; done; on_hosts $STAGE_NODES bash $R/scripts/convert_397b.sh) \
      > $R/logs/convert397-$job-$ctag.log 2>&1
    if [ -f $DIST/latest_checkpointed_iteration.txt ]; then
      for kv in ${kvs//,/ }; do export "$kv"; done; echo "=== convert ok with $ctag $(date -u)"; break
    fi
  done
  [ -f $DIST/latest_checkpointed_iteration.txt ] || { echo "=== convert failed, see logs/convert397-$job-*.log"; guard_done; exit 1; }
fi
LOCAL_W=0
if [ "${SGLANG_LOCAL_WEIGHTS:-0}" = 1 ]; then
  echo "=== stage full ckpt $(date -u) on $ROLLOUT_HOSTS"
  on_hosts $ROLLOUT_HOSTS bash -c "P=8 bash $R/scripts/stage_rollout_full.sh" > $R/logs/stagefull-$job.log 2>&1 \
    && LOCAL_W=1
  echo "=== stage full ckpt ok=$LOCAL_W $(date -u)"
fi
TASK_ENV=(-e DATA=${DATA:-dapo} -e TRAIN_NODES=${TRAIN_NODES} -e ROLLOUT_NODES=${ROLLOUT_NODES} -e ROUTER=infera)
# NeMo Gym is started only before the first variant that runs DATA=swe, so DAPO variants do not wait for it.
GYM_ENV=()
start_gym_once() {
  [ ${#GYM_ENV[@]} -gt 0 ] && return 0
  local SWE=$R/work/miles/examples/primus/mlperf_rl_mi355/swe GYM_OUT GYM_HEAD_IP k
  IFS=, read -r -a RH <<<"$ROLLOUT_HOSTS"
  echo "=== gym $(date -u)"
  GYM_OUT=$(bash $SWE/launch_gym.sh ${RH[0]} "$(IFS=,; echo "${RH[*]:1}")" $R/logs/gym-$job)
  echo "$GYM_OUT"; GYM_HEAD_IP=$(tail -1 <<<"$GYM_OUT")
  GYM_ENV=(-e NEMO_GYM_URL=http://$GYM_HEAD_IP:12000 -e SESSION_WORKERS=${SESSION_WORKERS:-32})
  for k in SWE_EVAL_DATA EVAL_INTERVAL EVAL_N SWE_PROMPT_DATA ROLLOUT_BATCH_SIZE N_SAMPLES; do
    [ -n "${!k:-}" ] && GYM_ENV+=(-e "$k=${!k}")
  done
}
echo "=== ray $(date -u)"
HEAD=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
# The GCS has marked freshly joined raylets dead under load (they exit); restart Ray until every node's GPUs show up.
for try in 1 2 3; do
  srun --ntasks-per-node=1 bash $R/scripts/ray_cluster.sh
  sleep 30
  ngpu=$(srun --overlap -N1 -n1 -w $HEAD docker exec ${CNAME} python3 -c \
    "import ray; ray.init(address='auto', logging_level='ERROR'); print(int(ray.cluster_resources().get('GPU', 0)))" 2>/dev/null | tail -1)
  echo "=== ray GPUs=$ngpu (try $try)"
  [ "$ngpu" = "$((8 * SLURM_NNODES))" ] && break
done
export NCCL_IB_HCA=${IB_HCA} NCCL_IB_GID_INDEX=${IB_GID_INDEX} NCCL_SOCKET_IFNAME=${SOCKET_IFNAME}
NENV=(-e GLOO_SOCKET_IFNAME=${SOCKET_IFNAME} $(nccl_env_args))
# VARIANTS: ';'-separated runs of run_397b.sh, each "tag:K=V,K=V" (env for that run), executed in order.
for variant in $(echo "${VARIANTS:-main:}" | tr ';' ' '); do
  tag=${variant%%:*}; envs=${variant#*:}
  EXTRA=(); vdata=${DATA:-dapo}
  for kv in $(echo "$envs" | tr ',' ' '); do EXTRA+=(-e "$kv"); [ "${kv%%=*}" = DATA ] && vdata=${kv#*=}; done
  VGYM=(); if [ "$vdata" = swe ]; then start_gym_once; VGYM=("${GYM_ENV[@]}"); fi
  echo "=== run397 $tag $(date -u) head=$HEAD data=$vdata env=$envs"
  srun --overlap -N1 -n1 -w $HEAD docker exec -e NUM_ROLLOUT=${NUM_ROLLOUT:-5} -e SGLANG_LOCAL_WEIGHTS=$LOCAL_W \
    -e RUN_TAG=$job-$tag "${NENV[@]}" "${TASK_ENV[@]}" "${VGYM[@]}" "${EXTRA[@]}" ${CNAME} bash $R/scripts/run_397b.sh \
    > $R/logs/run397-$job-$tag.log 2>&1
  echo "=== run397 $tag exit=$? $(date -u)"
  grep -E "rollout/raw_reward|train_rollout_logprob_abs_diff|perf/step_time" $R/logs/run397-$job-$tag.log | tail -12
done
guard_done
[ "${HOLD:-0}" = 1 ] && sleep infinity   # keep the nodes for follow-up srun --overlap work
srun --ntasks-per-node=1 docker rm -f ${CNAME} >/dev/null 2>&1
echo "=== done $(date -u)"
