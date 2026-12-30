#!/bin/bash
#SBATCH --job-name=safe-prep
#SBATCH --partition=amd-spur-v2
#SBATCH --account=amd-primus-cicd
#SBATCH --qos=amd-primus-cicd-qos
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --time=06:00:00
#SBATCH --propagate=NONE
#SBATCH --output=/shared_nfs/yuankach/mlperf-rl/logs/safe-prep-%j.out
# One-time NFS preparation for the Primus-SaFE runs: runs safe/prep_safe.sh on the allocated node's host.
# From the checkout the pods will use:
#   sbatch --export=ALL,CRUSOE_SCRIPTS=$PWD/examples/primus/mlperf_rl_crusoe examples/primus/mlperf_rl_crusoe/safe/prep_safe.sbatch
# The step's own log is $ROOT/logs/safe-prep-<job>.log (Spur forwards a step's output only when it ends).
S=${CRUSOE_SCRIPTS:-/shared_nfs/yuankach/mlperf-rl/work/miles-safe/examples/primus/mlperf_rl_crusoe}
srun --overlap -N1 -n1 --export=ALL bash $S/safe/prep_safe.sh </dev/null
