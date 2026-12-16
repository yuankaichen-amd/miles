#!/bin/bash
#SBATCH --job-name=mlperf-rl-397b
#SBATCH --nodes=16
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:mi300x:8
#SBATCH --exclusive
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/shared_inference/yuankach/mlperf-rl/logs/run16-%j.out
# Self-driving 16-node pipeline (no login-node watcher): containers -> 397B slice staging (resumable) ->
# PP15xEP8 conversion (skipped once done) -> 16-node Ray -> 8+8 run_397b.sh. Reruns from the top on requeue.
# VARIANTS="a:K=V,K=V;b:K=V" runs run_397b.sh once per variant with that env (see the loop below).
# SGLANG_LOCAL_WEIGHTS=1 (sbatch --export=ALL,SGLANG_LOCAL_WEIGHTS=1) also stages the full HF checkpoint to the NVMe of
# the 8 rollout nodes and has the SGLang engines load it instead of dummy weights; falls back to dummy load on failure.
R=/shared_inference/yuankach/mlperf-rl
job=$SLURM_JOB_ID
echo "=== start $(date -u) restart=${SLURM_RESTART_COUNT:-0}"; scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd' '
srun --ntasks-per-node=1 bash $R/scripts/start_container.sh
DIST=$R/models/Qwen3.5-397B-A17B_torch_dist
if [ ! -f $DIST/latest_checkpointed_iteration.txt ]; then
  export STAGE_NODES=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -15 | paste -sd,)
  echo "$STAGE_NODES" > $R/scripts/stage_nodes.txt
  echo "=== stage $(date -u)"
  srun --ntasks-per-node=1 -N15 -w $STAGE_NODES --export=ALL bash -c "P=2 bash $R/scripts/stage_397b_slice.sh"
  echo "=== convert $(date -u)"
  srun --ntasks-per-node=1 -N15 -w $STAGE_NODES --export=ALL bash $R/scripts/convert_397b.sh > $R/logs/convert397-$job.log 2>&1
  [ -f $DIST/latest_checkpointed_iteration.txt ] || { echo "=== convert failed, see logs/convert397-$job.log"; sleep infinity; }
fi
LOCAL_W=0
if [ "${SGLANG_LOCAL_WEIGHTS:-0}" = 1 ]; then
  # Miles gives the trainer the GPUs of the lowest Ray node IPs and the rollout engines the rest (placement_group.py).
  export ROLLOUT_HOSTS=$(for h in $(scontrol show hostnames "$SLURM_JOB_NODELIST"); do
    echo "$(getent ahostsv4 $h | awk 'NR==1{print $1}') $h"; done | sort -V | tail -${ROLLOUT_NODES:-8} | awk '{print $2}' | paste -sd,)
  echo "=== stage full ckpt $(date -u) on $ROLLOUT_HOSTS"
  srun --ntasks-per-node=1 bash -c 'D=/mnt/m2m_nobackup/yuankach-mlperf/models/Qwen3.5-397B-A17B; mkdir -p $D;
    find /shared_inference/models/Qwen/Qwen3.5-397B-A17B -maxdepth 1 -type f ! -name "*.safetensors" -exec cp -u {} $D/ \;'
  srun --ntasks-per-node=1 -N${ROLLOUT_NODES:-8} -w $ROLLOUT_HOSTS --export=ALL bash $R/scripts/stage_rollout_full.sh \
    > $R/logs/stagefull-$job.log 2>&1 && LOCAL_W=1
  echo "=== stage full ckpt ok=$LOCAL_W $(date -u)"
fi
echo "=== ray $(date -u)"
HEAD=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
# The GCS has marked freshly joined raylets dead under load (they exit); restart Ray until every node's GPUs show up.
for try in 1 2 3; do
  srun --ntasks-per-node=1 bash $R/scripts/ray_cluster.sh
  sleep 30
  ngpu=$(srun --overlap -N1 -n1 -w $HEAD docker exec mlperf_rl_$job python3 -c \
    "import ray; ray.init(address='auto', logging_level='ERROR'); print(int(ray.cluster_resources().get('GPU', 0)))" 2>/dev/null | tail -1)
  echo "=== ray GPUs=$ngpu (try $try)"
  [ "$ngpu" = "$((8 * SLURM_NNODES))" ] && break
done
# VARIANTS: ';'-separated runs of run_397b.sh, each "tag:K=V,K=V" (env for that run), executed in order.
for variant in $(echo "${VARIANTS:-main:}" | tr ';' ' '); do
  tag=${variant%%:*}; envs=${variant#*:}
  EXTRA=(); for kv in $(echo "$envs" | tr ',' ' '); do EXTRA+=(-e "$kv"); done
  echo "=== run397 $tag $(date -u) head=$HEAD env=$envs"
  srun --overlap -N1 -n1 -w $HEAD docker exec -e NUM_ROLLOUT=${NUM_ROLLOUT:-5} -e SGLANG_LOCAL_WEIGHTS=$LOCAL_W \
    -e RUN_TAG=$job-$tag "${EXTRA[@]}" mlperf_rl_$job bash $R/scripts/run_397b.sh \
    > $R/logs/run397-$job-$tag-r${SLURM_RESTART_COUNT:-0}.log 2>&1
  echo "=== run397 $tag exit=$? $(date -u)"
done
sleep infinity   # keep the nodes for follow-up srun --overlap work
