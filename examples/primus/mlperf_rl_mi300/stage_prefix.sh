#!/bin/bash
# Copy small files plus shards 1..N (sorted) of a checkpoint to node-local NVMe; resumable. Usage: stage_prefix.sh <src> <N>
set -euo pipefail
SRC=$1; N=$2
DST=/mnt/m2m_nobackup/yuankach-mlperf/models/$(basename $SRC)
mkdir -p $DST
find $SRC -maxdepth 1 -type f ! -name '*.safetensors' -exec cp -u {} $DST/ \;
copy_one() { local f=$1 have; have=$(stat -c %s "$DST/$f" 2>/dev/null || echo 0)
  dd if="$SRC/$f" of="$DST/$f" bs=16M iflag=skip_bytes oflag=seek_bytes skip=$have seek=$have conv=notrunc status=none; }
export -f copy_one; export SRC DST
t0=$(date +%s)
ls $SRC | grep '\.safetensors$' | sort | head -$N | while read -r f; do
  [ "$(stat -c %s $DST/$f 2>/dev/null)" = "$(stat -c %s $SRC/$f)" ] || echo $f; done | xargs -r -P ${P:-4} -I{} bash -c 'copy_one {}'
echo "staged $N shards to $DST in $(( $(date +%s)-t0 ))s ($(du -sh $DST | cut -f1))"
