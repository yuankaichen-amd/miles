#!/bin/bash
# Login-side driver for the requeued 16-node job: containers -> (resumable) slice staging -> PP15xEP8 conversion.
R=/shared_inference/yuankach/mlperf-rl
job=${1:-633560}
until [ "$(squeue -h -j $job -o %T 2>/dev/null)" = RUNNING ]; do sleep 60; done
sleep 120
date -u
# PP stages map to the job's first 15 nodes; staging is resumable, so nodes that kept their slice skip the copy.
export STAGE_NODES=$(scontrol show hostnames "$(squeue -h -j $job -o %N)" | head -15 | paste -sd,)
echo "$STAGE_NODES" > $R/scripts/stage_nodes.txt
srun --overlap --jobid $job --ntasks-per-node=1 bash $R/scripts/start_container.sh
srun --overlap --jobid $job --ntasks-per-node=1 -N15 -w $STAGE_NODES --export=ALL bash -c "P=2 bash $R/scripts/stage_397b_slice.sh"
date -u
srun --overlap --jobid $job --ntasks-per-node=1 -N15 -w $STAGE_NODES --export=ALL bash $R/scripts/convert_397b.sh
date -u
# 8+8 run (short pipeline check) once the torch_dist checkpoint exists.
[ -f $R/models/Qwen3.5-397B-A17B_torch_dist/latest_checkpointed_iteration.txt ] || { echo "no 397B torch_dist"; exit 1; }
srun --overlap --jobid $job --ntasks-per-node=1 bash $R/scripts/ray_cluster.sh
HEAD=$(scontrol show hostnames "$(squeue -h -j $job -o %N)" | head -1)
srun --overlap --jobid $job -w $HEAD docker exec -e NUM_ROLLOUT=${NUM_ROLLOUT:-5} mlperf_rl_$job bash $R/scripts/run_397b.sh \
  > $R/logs/run397-$job.log 2>&1
date -u
