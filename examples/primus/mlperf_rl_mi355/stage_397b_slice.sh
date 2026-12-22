#!/bin/bash
# One task per node: copy only the shards holding this node's PP stage (LAYERS_PER_STAGE layers) of the
# Qwen3.5-397B HF checkpoint, plus embed/norm/lm_head and the small files, to node-local NVMe.
set -euo pipefail
SRC=/shared_nfs/yuankach/mlperf-rl/models/qwen35-397b-a17b
DST=/mnt/m2m_nobackup/yuankach-mlperf/models/Qwen3.5-397B-A17B
LPS=${LAYERS_PER_STAGE:-4}
RANK=$SLURM_NODEID
if [ -n "${STAGE_NODES:-}" ]; then IFS=, read -r -a NODES <<<"$STAGE_NODES"; for i in "${!NODES[@]}"; do [ "${NODES[$i]%%.*}" = "$(hostname -s)" ] && RANK=$i; done; fi
mkdir -p $DST
find $SRC -maxdepth 1 -type f ! -name 'model.safetensors-*' -exec cp -u {} $DST/ \;
mapfile -t FILES < <(python3 - $SRC $RANK $LPS <<'PY'
import json, re, sys
src, rank, lps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
wm = json.load(open(f"{src}/model.safetensors.index.json"))["weight_map"]
lo, hi = rank * lps, rank * lps + lps
need = set()
for k, f in wm.items():
    m = re.search(r"language_model\.layers\.(\d+)\.", k)
    if (m and lo <= int(m.group(1)) < hi) or re.search(r"(embed_tokens|language_model\.norm|lm_head)", k):
        need.add(f)
print("\n".join(sorted(need)))
PY
)
t0=$(date +%s)
# Resumable: append to a partial file from its current size. P streams per node; 8 x 15 nodes stalled the NFS server.
copy_one() { local f=$1 have; have=$(stat -c %s "$DST/$f" 2>/dev/null || echo 0)
  dd if="$SRC/$f" of="$DST/$f" bs=16M iflag=skip_bytes oflag=seek_bytes skip=$have seek=$have conv=notrunc status=none; }
export -f copy_one; export SRC DST
printf '%s\n' "${FILES[@]}" | while read -r f; do
  [ "$(stat -c %s $DST/$f 2>/dev/null)" = "$(stat -c %s $SRC/$f)" ] || echo $f; done | xargs -r -P ${P:-2} -I{} bash -c 'copy_one {}'
echo "$(hostname) node$RANK staged ${#FILES[@]} shards in $(( $(date +%s)-t0 ))s"
