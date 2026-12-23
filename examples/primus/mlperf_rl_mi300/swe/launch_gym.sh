#!/bin/bash
# Start NeMo Gym on hosts of the current Slurm allocation, from the batch script: the head (start_gym.sh, servers and
# Ray head) on <head host> and Ray workers (gym_worker.sh) on <worker hosts>. Every host runs episodes; per-host Ray
# CPUs are sized so GYM_CONCURRENCY (default 512, the episodes one rollout batch keeps in flight) episodes fit. The srun steps keep running in the background. Waits
# until the servers and every Ray node are up, then prints the head IP as the last line of stdout.
# usage: launch_gym.sh <head host> <comma-separated worker hosts, or ""> <log path prefix>
R=/shared_inference/yuankach/mlperf-rl
SWE=$R/work/miles/examples/primus/mlperf_rl_mi300/swe
G=$R/work/gym-ref
HEAD_HOST=$1; WORKERS=$2; LOG=$3
unset ROCR_VISIBLE_DEVICES
n_workers=0; [ -n "$WORKERS" ] && n_workers=$(tr ',' '\n' <<<"$WORKERS" | wc -l)
n=$(( n_workers + 1 ))
CONC=${GYM_CONCURRENCY:-512}
CPUS=$(( (CONC + 10 * n - 1) / (10 * n) + 1 ))
HEAD_IP=$(srun --overlap -N1 -n1 -w "$HEAD_HOST" hostname -I | awk '{print $1}')
srun --overlap -N1 -n1 -w "$HEAD_HOST" bash -c "GYM_RAY_CPUS=$CPUS GYM_CONCURRENCY=$CONC bash $SWE/start_gym.sh" \
  > "$LOG.log" 2>&1 < /dev/null &
if [ "$n_workers" -gt 0 ]; then
  srun --overlap -N"$n_workers" --ntasks-per-node=1 -w "$WORKERS" \
    --export=ALL,GYM_HEAD=$HEAD_IP,GYM_WORKER_CPUS=$CPUS bash "$SWE/gym_worker.sh" > "$LOG-workers.log" 2>&1 < /dev/null &
fi
nodes=0
for _ in $(seq 1 180); do
  nodes=$("$G/.venv/bin/ray" status --address "$HEAD_IP:6390" 2>/dev/null | grep -c ' node_')
  grep -q "All 3 / 3 servers ready" "$LOG.log" 2>/dev/null && [ "$nodes" -ge "$n" ] && break
  sleep 10
done
echo "gym on $HEAD_HOST ($HEAD_IP): $nodes/$n Ray nodes, $CPUS CPUs each, concurrency $CONC, $(grep -c 'All 3 / 3 servers ready' "$LOG.log") ready lines"
echo "$HEAD_IP"
