#!/bin/bash
#SBATCH --job-name=mlperf-rl-smoke35
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --time=04:00:00
#SBATCH --open-mode=append
#SBATCH --output=/shared_nfs/yuankach/mlperf-rl/logs/smoke35-%j.out
# Self-driving 1-node Qwen3.5-35B-A3B feature smoke (DAPO-Math): container, NVMe staging, torch_dist conversion,
# then run_smoke_35b.sh train (Primus trainer, SGLang behind Infera, fully async, R3, zigzag CP, dynamic batching).
# env: NUM_ROLLOUT (default 4), plus run_smoke_35b.sh's.
set -uo pipefail
source /shared_nfs/yuankach/mlperf-rl/scripts/env.sh
guard_resubmit ${ROOT}/scripts/smoke35.sbatch
job=$SLURM_JOB_ID
echo "=== start $(date -u) on $(hostname)"
bash ${ROOT}/scripts/start_container.sh
P=16 bash ${ROOT}/scripts/stage_model.sh ${MODELS}/Qwen3.5-35B-A3B
echo "=== convert $(date -u)"
docker exec ${CNAME} bash ${ROOT}/scripts/run_smoke_35b.sh convert > ${ROOT}/logs/smoke35-$job-convert.log 2>&1
echo "=== convert exit=$? $(date -u)"; tail -3 ${ROOT}/logs/smoke35-$job-convert.log
echo "=== train $(date -u)"
docker exec -e NUM_ROLLOUT=${NUM_ROLLOUT:-4} ${CNAME} bash ${ROOT}/scripts/run_smoke_35b.sh train \
  > ${ROOT}/logs/smoke35-$job-train.log 2>&1
rc=$?
echo "=== train exit=$rc $(date -u)"
grep -E "rollout/raw_reward|train_rollout_logprob_abs_diff|perf/step_time|Traceback|Error" ${ROOT}/logs/smoke35-$job-train.log | tail -30
guard_done
echo "=== done $(date -u)"
