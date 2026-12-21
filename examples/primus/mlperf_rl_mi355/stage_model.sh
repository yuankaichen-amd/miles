#!/bin/bash
# usage: stage_model.sh <src_dir> -> /mnt/m2m_nobackup/yuankach-mlperf/models/<name>, parallel, resumable, recursive
# (torch_dist checkpoints keep their shards and the hidden .metadata under release/)
src=$1; L=/mnt/m2m_nobackup/yuankach-mlperf/models/$(basename $src); mkdir -p $L
t0=$(date +%s)
cd $src && find . -type f -printf '%P %s\n' | while read -r f s; do
  [ "$(stat -c %s $L/$f 2>/dev/null)" = "$s" ] || echo "$f"; done | xargs -r -P ${P:-16} -I{} cp --parents {} $L/
echo "staged $(du -sh $L | cut -f1) in $(( $(date +%s)-t0 ))s"
