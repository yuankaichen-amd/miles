#!/bin/bash
# NFS read/write throughput probe for checkpoint load (item 3 prefetch, item 2 reader threads) and save (item 4).
# Reads use different rank files per subtest so the page cache from one subtest cannot help the next.
set -uo pipefail
CK=${CK:-/shared_inference/yuankach/glm53/ckpt/glm53-flydsl-rl-base}
IT=$(cat "${CK}/latest_checkpointed_iteration.txt")
D=${CK}/iter_$(printf %07d "${IT}")
W=${SCRATCH:-/shared_inference/yuankach/glm53/debug/pool-tests/io-$$}/w
mkdir -p "${W}"
echo "host $(hostname) iteration ${IT} dir ${D}; mem $(free -g | awk '/Mem/{print $2" GB total, "$7" GB available"}')"
gb() { stat -c %s "$@" | awk '{s+=$1} END{printf "%.1f", s/1e9}'; }

par_read() {  # label, files...
  local label=$1; shift
  local n=$# t0 t1 g
  g=$(gb "$@")
  t0=$(date +%s.%N)
  for f in "$@"; do dd if="$f" of=/dev/null bs=16M status=none & done
  wait
  t1=$(date +%s.%N)
  awk -v l="${label}" -v n="$n" -v g="$g" -v a="$t0" -v b="$t1" 'BEGIN{printf "READ %-28s streams=%-3d %6.1f GB %7.1f s %7.2f GB/s\n", l, n, g, b-a, g/(b-a)}'
}

par_write() {  # label, streams, gb_each
  local label=$1 n=$2 each=$3 t0 t1
  t0=$(date +%s.%N)
  for i in $(seq 1 "$n"); do dd if=/dev/zero of="${W}/w_${label}_${i}" bs=16M count=$(( each * 64 )) conv=fsync status=none & done
  wait
  t1=$(date +%s.%N)
  awk -v l="${label}" -v n="$n" -v g="$(( n * each ))" -v a="$t0" -v b="$t1" 'BEGIN{printf "WRITE %-27s streams=%-3d %6.1f GB %7.1f s %7.2f GB/s\n", l, n, g*1.073741824, b-a, g*1.073741824/(b-a)}'
  rm -f "${W}"/w_"${label}"_*
}

f() { echo "${D}/__$1_0.distcp"; }

par_read "cold 1 file"            "$(f 0)"
par_read "cold 8 files (1 node)"  $(for r in 8 9 10 11 12 13 14 15; do f $r; done)
par_read "warm 8 files (re-read)" $(for r in 8 9 10 11 12 13 14 15; do f $r; done)
par_read "cold 16 files"          $(for r in $(seq 16 31); do f $r; done)

# Chunked reads like a dist-ckpt loader: 64 MiB requests over one cold file, 1 vs 8 threads.
python3 - "$(f 32)" "$(f 33)" <<'PY'
import os, sys, time, concurrent.futures as cf
def run(path, threads, chunk=64 << 20):
    size = os.path.getsize(path)
    offs = list(range(0, size, chunk))
    fd = os.open(path, os.O_RDONLY)
    t0 = time.time()
    with cf.ThreadPoolExecutor(threads) as ex:
        list(ex.map(lambda o: len(os.pread(fd, chunk, o)), offs))
    dt = time.time() - t0
    os.close(fd)
    print(f"READ chunked 64MiB threads={threads:<3d}        {size/1e9:6.1f} GB {dt:7.1f} s {size/1e9/dt:7.2f} GB/s", flush=True)
run(sys.argv[1], 1)
run(sys.argv[2], 8)
PY

par_write "1 stream"   1 8
par_write "8 streams"  8 4
par_write "16 streams" 16 2
grep -E "^\S+ /shared_inference " /proc/mounts | head -1
rm -rf "${W}"
