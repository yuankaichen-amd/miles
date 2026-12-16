#!/bin/bash
#SBATCH --job-name=mlperf-rl-16n
#SBATCH --nodes=16
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:mi300x:8
#SBATCH --exclusive
#SBATCH --time=04:00:00
#SBATCH --output=/shared_inference/yuankach/mlperf-rl/logs/hold16-%j.out
# Holds 16 nodes (8 trainer + 8 SGLang); work is launched into it with srun --overlap --jobid.
scontrol show hostnames "$SLURM_JOB_NODELIST"; date -u
srun --ntasks-per-node=1 bash -c 'docker pull -q rocm/sgl-dev:miles-rocm10-mi30x-20261208 >/dev/null && echo "$(hostname) pulled"'
sleep infinity
