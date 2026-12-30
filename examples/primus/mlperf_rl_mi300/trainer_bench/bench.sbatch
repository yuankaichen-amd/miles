#!/bin/bash
#SBATCH --job-name=trainer-bench-397b
#SBATCH --partition=amd-arad-burst
#SBATCH --account=amd-rccl-guest
#SBATCH --qos=low
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:mi300x:8
#SBATCH --exclusive
#SBATCH --time=04:00:00
#SBATCH --propagate=NONE
#SBATCH --output=/shared_inference/yuankach/mlperf-rl/work/trainer-bench/logs/bench-%j.out
# Train-only 397B benchmark: one container per node, Ray across the allocation, then bench_397b.sh once per line of
# EXPS (a file of "VAR=value ... [-- extra flags]" lines; blank lines and # comments are skipped). Each experiment gets
# a fresh Ray cluster. A per-node GPU sampler (busy %, VRAM, power every 2 s) runs for the whole job.
# env: EXPS (required), EXP_TIMEOUT_MIN (50, per experiment), MAKE_BATCH=1 to (re)build the synthetic batch first.
ulimit -Su $(ulimit -Hu)
R=/shared_inference/yuankach/mlperf-rl
B=$R/work/miles-prof/examples/primus/mlperf_rl_mi300/trainer_bench
job=$SLURM_JOB_ID
mkdir -p $R/work/trainer-bench/done
export CNAME=trainer_bench_$job
NODES=$(scontrol show hostnames "$SLURM_JOB_NODELIST")
HEAD=$(head -1 <<<"$NODES")
echo "=== start $(date -u) job=$job nodes: $(echo $NODES)"

srun --ntasks-per-node=1 bash $B/start_container.sh
GPUMON=$R/work/trainer-bench/gpumon/$job
mkdir -p $GPUMON
srun --overlap --ntasks-per-node=1 bash -c '
  while :; do
    echo "=== $(date -u +%s)"
    rocm-smi --showuse --showmemuse --showpower --showmeminfo vram --csv 2>/dev/null | grep -v "^$"
    sleep 2
  done > '$GPUMON'/$(hostname).csv' &
MON_PID=$!

if [ "${MAKE_BATCH:-0}" = 1 ]; then
  srun --overlap -N1 -n1 -w $HEAD docker exec $CNAME bash -c \
    "cd $R/work/miles-prof && PYTHONPATH=$R/work/miles-prof:\$PYTHONPATH python3 $B/make_batch.py --out $R/work/trainer-bench/batch-656867 ${MAKE_BATCH_ARGS:-}"
fi

i=0
while IFS= read -r line; do
  line=${line%%#*}
  [ -z "${line// }" ] && continue
  i=$((i + 1))
  envs=${line%%--*}
  extra=""
  [[ "$line" == *--* ]] && extra=${line#*-- }
  tag=$(grep -o 'TAG=[^ ]*' <<<"$envs" | cut -d= -f2)
  # burst jobs get preempted and requeued; finished experiments are skipped on restart
  if [ -n "$tag" ] && [ -e $R/work/trainer-bench/done/$tag ]; then echo "=== exp $i skip (done): $tag"; continue; fi
  log=$R/work/trainer-bench/logs/bench-$job-exp$i${SLURM_RESTART_COUNT:+-r$SLURM_RESTART_COUNT}.log
  echo "=== exp $i $(date -u +%T): $line"
  srun --ntasks-per-node=1 bash $R/scripts/ray_cluster.sh < /dev/null
  sleep 20
  # shellcheck disable=SC2086
  timeout ${EXP_TIMEOUT_MIN:-50}m srun --overlap -N1 -n1 -w $HEAD docker exec $CNAME env NODES=$SLURM_NNODES $envs \
    bash $B/bench_397b.sh $extra < /dev/null > $log 2>&1
  rc=$?
  echo "=== exp $i exit=$rc $(date -u +%T)"
  [ $rc = 0 ] && [ -n "$tag" ] && touch $R/work/trainer-bench/done/$tag
  grep -h "perf.py.*perf [0-9]*:" $log | sed 's/.*perf.py/perf.py/' | cut -c1-900
done < "$EXPS"

kill $MON_PID 2>/dev/null
srun --ntasks-per-node=1 bash -c "docker rm -f $CNAME >/dev/null 2>&1"
echo "=== end $(date -u)"
