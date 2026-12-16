#!/bin/bash
#SBATCH --job-name=mlperf-rl-hold
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:mi300x:8
#SBATCH --exclusive
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/shared_inference/yuankach/mlperf-rl/logs/hold-%j.out
# 1-node dev box. Resumes the SIF download on every (re)start; work is launched with srun --overlap.
hostname; date -u
docker pull -q rocm/sgl-dev:miles-rocm10-mi30x-20261208
sleep infinity
