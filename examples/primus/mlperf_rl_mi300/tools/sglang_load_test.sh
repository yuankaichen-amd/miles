#!/bin/bash
# Host side, 1 node: time an SGLang TP8 load of Qwen3.5-397B and count NFS bytes read from the server meanwhile.
# usage: sglang_load_test.sh <name> <model_path> <window_s|0 = until loaded> [extra sglang args...]
# Prints shards loaded, elapsed time, and NFS server-read bytes (/proc/self/mountstats, /shared_inference mount).
set -uo pipefail
source /shared_inference/yuankach/mlperf-rl/scripts/env.sh
name=$1; model=$2; window=$3; shift 3
LOG=${ROOT}/logs/sgl-load-${name}-${SLURM_JOB_ID}.log
nfs_read_bytes() {
  # "bytes:" fields: normal-read normal-write direct-read direct-write server-read server-write ...
  awk '/^device .* mounted on \/shared_inference /{m=1;next} /^device /{m=0} m && $1=="bytes:"{print $6; exit}' /proc/self/mountstats
}
docker exec ${CNAME} bash ${ROOT}/scripts/clean_inside.sh
sync
b0=$(nfs_read_bytes); t0=$(date +%s)
docker exec -d -e SGLANG_USE_AITER=1 -e HIP_FORCE_DEV_KERNARG=1 -e SGLANG_DISABLE_MULTIMEM_AG=1 ${CNAME} bash -c \
  "python3 -m sglang.launch_server --model-path $model --tp 8 --trust-remote-code --context-length 65536 \
   --mem-fraction-static 0.75 --kv-cache-dtype bfloat16 --disable-custom-all-reduce --disable-decode-cuda-graph --disable-prefill-cuda-graph \
   --skip-server-warmup --port 31000 $* > $LOG 2>&1"
loaded=""
while :; do
  sleep 10
  el=$(( $(date +%s) - t0 ))
  if grep -qE "Load weight end|weight loading completed|Memory pool end" $LOG 2>/dev/null; then loaded=yes; break; fi
  if grep -qE "Traceback|Error:|^sglang serve: error" $LOG 2>/dev/null; then echo "error, see $LOG"; break; fi
  [ "$window" -gt 0 ] && [ $el -ge $window ] && break
  [ $el -ge 7200 ] && break
done
el=$(( $(date +%s) - t0 )); b1=$(nfs_read_bytes)
shards=$(grep -oE "[0-9]+/[0-9]+ \[" $LOG | tail -1)
python3 - <<EOF
gb=(${b1}-${b0})/1e9
print(f"$name: loaded=${loaded:-no} elapsed_s=$el shards='${shards}' nfs_read_GB={gb:.1f} nfs_MBps={gb*1e3/max($el,1):.0f}")
EOF
grep -oE "Load weight end.*" $LOG | head -1
docker exec ${CNAME} bash ${ROOT}/scripts/clean_inside.sh
