#!/bin/bash
#SBATCH --job-name=mlperf-swe35
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --time=06:00:00
#SBATCH --open-mode=append
#SBATCH --output=/shared_nfs/yuankach/mlperf-rl/logs/swe35-%j.out
# Self-driving Qwen3.5-35B-A3B SWE job (no login-node watcher). Node 0 runs the Miles container (trainer, SGLang,
# session servers) and the NeMo Gym head; every node runs Gym episodes, GYM_CONCURRENCY in total.
# env (sbatch --export=ALL,...): EVAL_ONLY, NUM_ROLLOUT, SWE_EVAL_DATA, SWE_PROMPT_DATA, EVAL_N, ROLLOUT_BATCH_SIZE,
#      N_SAMPLES (see run_swe_35b.sh and swe_args.sh), GYM_CONCURRENCY (default 256)
ulimit -Su $(ulimit -Hu)
R=/shared_nfs/yuankach/mlperf-rl
SWE=$R/work/miles/examples/primus/mlperf_rl_mi355/swe
job=$SLURM_JOB_ID; tag=r${SLURM_RESTART_COUNT:-0}
mapfile -t NODES < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
HEAD=${NODES[0]}; N=${#NODES[@]}
echo "=== start $(date -u) restart=${SLURM_RESTART_COUNT:-0} nodes=${NODES[*]}"

srun -N1 -n1 -w $HEAD bash -c "bash $R/scripts/start_container.sh &&
  P=16 bash $R/scripts/stage_model.sh $R/models/Qwen3.5-35B-A3B &&
  P=16 bash $R/scripts/stage_model.sh $R/models/Qwen3.5-35B-A3B_torch_dist"

echo "=== gym $(date -u)"
GYM_OUT=$(bash $SWE/launch_gym.sh $HEAD "$(printf '%s\n' "${NODES[@]:1}" | paste -sd,)" $R/logs/gym-$job-$tag)
echo "$GYM_OUT"; HEAD_IP=$(tail -1 <<<"$GYM_OUT")

ENVS=(-e NEMO_GYM_URL=http://$HEAD_IP:12000)
for k in EVAL_ONLY NUM_ROLLOUT SWE_EVAL_DATA SWE_PROMPT_DATA EVAL_N EVAL_INTERVAL ROLLOUT_BATCH_SIZE N_SAMPLES; do
  [ -n "${!k:-}" ] && ENVS+=(-e "$k=${!k}")
done
echo "=== miles $(date -u) ${ENVS[*]}"
# The step writes the log on the node: Spur does not forward its output live while the Gym steps run.
srun --overlap -N1 -n1 -w $HEAD bash -c "docker exec ${ENVS[*]} mlperf_rl_$job bash $SWE/run_swe_35b.sh \
  > $R/logs/swe35-$job-$tag.log 2>&1"
echo "=== miles exit=$? $(date -u)"
grep -o "eval 0: .*" $R/logs/swe35-$job-$tag.log | grep -o "'eval/swe_val[^,]*" || true
