#!/bin/bash
# One task per rollout node (srun -w $ROLLOUT_HOSTS --ntasks-per-node=1): put the full Qwen3.5-397B HF checkpoint on
# every rollout node's NVMe while reading it from NFS only once. The NFS export serves ~1 GB/s in total across all
# clients, so 8 independent full copies would take ~2 h.
#   phase 1: node i copies shards with index % N == i from NFS (resumable dd)
#   phase 2: node i pulls every other shard from the peer that owns it (rsync over ssh, one stream per peer)
# Needs ROLLOUT_HOSTS (comma list, same order on every node) and a shared marker dir.
set -euo pipefail
SRC=${SRC:-/shared_nfs/yuankach/mlperf-rl/models/qwen35-397b-a17b}
DST=${DST:-/mnt/m2m_nobackup/yuankach-mlperf/models/Qwen3.5-397B-A17B}
MARK=${MARK:-/shared_nfs/yuankach/mlperf-rl/work/stage-marks/${SLURM_JOB_ID}}
IFS=, read -r -a HOSTS <<<"$ROLLOUT_HOSTS"
N=${#HOSTS[@]}; ME=$(hostname); I=-1
for k in "${!HOSTS[@]}"; do [ "${HOSTS[$k]}" = "$ME" ] && I=$k; done
[ $I -ge 0 ] || { echo "$ME not in ROLLOUT_HOSTS"; exit 1; }
mkdir -p $DST $MARK
find $SRC -maxdepth 1 -type f ! -name '*.safetensors' -exec cp -u {} $DST/ \;
mapfile -t SHARDS < <(ls $SRC | grep '\.safetensors$' | sort)
complete() { [ "$(stat -c %s $DST/$1 2>/dev/null)" = "$(stat -c %s $SRC/$1)" ]; }
copy_one() { local f=$1 have; have=$(stat -c %s "$DST/$f" 2>/dev/null || echo 0)
  dd if="$SRC/$f" of="$DST/$f" bs=16M iflag=skip_bytes oflag=seek_bytes skip=$have seek=$have conv=notrunc status=none; }
export -f copy_one; export SRC DST
t0=$(date +%s)
for k in "${!SHARDS[@]}"; do [ $((k % N)) = $I ] && ! complete ${SHARDS[$k]} && echo ${SHARDS[$k]}; done \
  | xargs -r -P ${P:-2} -I{} bash -c 'copy_one {}'
touch $MARK/$ME.p1
echo "$ME phase1 $(( $(date +%s)-t0 ))s"
while [ $(ls $MARK | grep -c '\.p1$') -lt $N ]; do sleep 10; done
t1=$(date +%s)
for j in "${!HOSTS[@]}"; do
  [ $j = $I ] && continue
  ( for k in "${!SHARDS[@]}"; do [ $((k % N)) = $j ] && ! complete ${SHARDS[$k]} && echo ${SHARDS[$k]}; done ) > /tmp/stage_from_$j.txt
  [ -s /tmp/stage_from_$j.txt ] && rsync -a --inplace --files-from=/tmp/stage_from_$j.txt \
    -e "ssh -o BatchMode=yes -o StrictHostKeyChecking=no -c aes128-gcm@openssh.com" ${HOSTS[$j]}:$DST/ $DST/ &
done
wait
bad=0; for f in "${SHARDS[@]}"; do complete $f || { echo "$ME incomplete $f"; bad=1; }; done
echo "$ME phase2 $(( $(date +%s)-t1 ))s total $(( $(date +%s)-t0 ))s ok=$((1-bad))"
[ $bad = 0 ] && touch $MARK/$ME.done
exit $bad
