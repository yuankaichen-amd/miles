#!/bin/bash
# Run on a trainer node (srun --overlap -w <node>): every 15 s append "<UTC time> <autotunes> <autotune seconds>"
# summed over the stdout logs of the Megatron trainer worker processes in the run container. Usage: autotune_sampler.sh <job> <out>
CN=mlperf_rl_$1; OUT=$2
while true; do
  docker exec $CN bash -c 'cd /tmp/ray/session_latest/logs 2>/dev/null && for e in $(grep -l "MegatronTrainRayActor\|actor_cell00000_rank" worker-*.err 2>/dev/null); do cat ${e%.err}.out; done 2>/dev/null' \
    | awk -v t="$(date -u +%H:%M:%S)" '/finished after/{n++; s+=gensub(/.*finished after ([0-9.]+)s.*/,"\\1",1)} END{printf "%s %d %.1f\n", t, n, s}' >> $OUT
  sleep 15
done
