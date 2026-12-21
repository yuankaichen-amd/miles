#!/bin/bash
# NFS read throughput on one node: single stream, then N parallel streams, O_DIRECT (no page cache), 2 GB per stream.
# Each test uses shards no earlier test touched.  usage: nfs_bw.sh <N>...
SRC=/shared_nfs/yuankach/mlperf-rl/models/qwen35-397b-a17b
mapfile -t SH < <(ls $SRC/*.safetensors | sort -r)
i=0
for n in "$@"; do
  t0=$(date +%s.%N)
  for k in $(seq 1 $n); do
    dd if=${SH[$i]} of=/dev/null bs=16M count=128 iflag=direct status=none &
    i=$((i+1))
  done
  wait
  t1=$(date +%s.%N)
  python3 -c "n=$n; dt=$t1-$t0; print(f'$(hostname) streams={n:3d} total_GB={2*n:4d} time_s={dt:6.1f} aggregate_MBps={2048*n/dt:7.0f} per_stream_MBps={2048/dt:6.0f}')"
done
