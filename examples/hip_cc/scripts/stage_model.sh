#!/bin/bash
# Stage one HF checkpoint to node-local NVMe (same method as jobs/p0a_stage.sh, with the source,
# destination and log directory as arguments): 16 parallel streams, each file's sha256 taken from the
# bytes read off NFS while copying, then the local copy hashed again and compared.
#   stage_model.sh <src_dir> <dst_dir> <log_dir>
set -uo pipefail
SRC=$1 DST=$2 LOG=$3
mkdir -p "$DST" "$LOG"
cd "$SRC" || exit 1
need=$(du -sb . | cut -f1)
have=$(du -sb "$DST" 2>/dev/null | cut -f1)
free=$(df -B1 --output=avail "$DST" | tail -1)
if [ $(( need - ${have:-0} )) -gt "$free" ]; then
  echo "[$(date -u +%T)] $(hostname): not enough space on $(df --output=target "$DST" | tail -1): need $need, have ${have:-0}, free $free"
  exit 1
fi
echo "[$(date -u +%T)] start $(hostname) ${SRC##*/}: $(find . -maxdepth 1 -type f | wc -l) files, $need bytes"
copy_one() {
  f=$1
  if [ -f "$LOG/src/$f.sha256" ] && [ "$(stat -c %s "$DST/$f" 2>/dev/null)" = "$(stat -c %s "$f")" ]; then return 0; fi
  mkdir -p "$LOG/src"
  h=$(cat "$f" | tee "$DST/$f" | sha256sum | cut -d' ' -f1) && echo "$h  $f" > "$LOG/src/$f.sha256"
}
export -f copy_one; export DST LOG
find . -maxdepth 1 -type f -printf '%P\n' | sort | xargs -P 16 -I{} bash -c 'copy_one "$1"' _ {}
echo "[$(date -u +%T)] copied; hashing the local copy"
find "$LOG/src" -maxdepth 1 -name '*.sha256' -exec cat {} + | sort -k2 > "$LOG/source.sha256"
(cd "$DST" && find . -maxdepth 1 -type f ! -name .staged -printf '%P\n' | sort | xargs -P 16 -n 1 sha256sum) | sort -k2 > "$LOG/local.sha256"
src_n=$(find "$SRC" -maxdepth 1 -type f | wc -l); dst_n=$(find "$DST" -maxdepth 1 -type f ! -name .staged | wc -l)
src_b=$(find "$SRC" -maxdepth 1 -type f -printf '%s\n' | awk '{s+=$1} END{print s}')
dst_b=$(find "$DST" -maxdepth 1 -type f ! -name .staged -printf '%s\n' | awk '{s+=$1} END{print s}')
sizes=$(diff <(cd "$SRC" && find . -maxdepth 1 -type f -printf '%P %s\n' | sort) <(cd "$DST" && find . -maxdepth 1 -type f ! -name .staged -printf '%P %s\n' | sort) | wc -l)
if [ "$src_n" = "$dst_n" ] && [ "$src_b" = "$dst_b" ] && [ "$sizes" = 0 ] && cmp -s "$LOG/source.sha256" "$LOG/local.sha256"; then
  echo "$src_b" > "$DST/.staged"
  echo "[$(date -u +%T)] VERIFIED $(hostname) ${SRC##*/}: $dst_n files, $dst_b bytes, every sha256 matches the NFS source"
else
  echo "[$(date -u +%T)] MISMATCH $(hostname) ${SRC##*/}: files $src_n/$dst_n bytes $src_b/$dst_b size diffs $sizes"
  diff "$LOG/source.sha256" "$LOG/local.sha256" | head
  exit 1
fi
