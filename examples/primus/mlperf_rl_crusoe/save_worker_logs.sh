#!/bin/bash
# Copy this node's trainer worker logs out of the run container before teardown removes it.
# usage: save_worker_logs.sh <dir> <container>   (files go to <dir>/<host>/)
D=$1/$(hostname -s); C=$2
mkdir -p "$D"
docker inspect "$C" >/dev/null 2>&1 || { echo "$(hostname -s): no container $C"; exit 0; }
L=/tmp/ray/session_latest/logs
docker exec "$C" bash -c "cd $L && files=\$(grep -l MegatronTrainRayActor worker-*.err worker-*.out 2>/dev/null); tar czf - \$files raylet.out raylet.err 2>/dev/null" > "$D/trainer-worker-logs.tgz"
docker exec "$C" bash -c "grep -h -E 'optimizer step host|first microbatch forward|data preprocess split|peak memory rollout|synthetic warm-up|gpu timing|  part=|  busy |  item|recompute by stage|HSA_STATUS|hang analysis' $L/worker-*.err 2>/dev/null | tail -n 20000" > "$D/key-lines.txt"
dmesg 2>/dev/null | tail -n 200 > "$D/dmesg-tail.txt"
echo "$(hostname -s): saved $(du -sh "$D" | cut -f1) to $D"
