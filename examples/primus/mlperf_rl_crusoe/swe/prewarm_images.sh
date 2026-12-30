#!/bin/bash
# Import every task SIF as a Docker image on this node (sif2docker.sh), so that no episode waits on an import.
# Already-imported images cost one `docker image inspect`. Prints the image count before and after.
# env: SIF_DIR (task SIFs), PREWARM_JOBS (parallel imports, default 16)
R=/shared_nfs/yuankach/mlperf-rl
SIF_DIR=${SIF_DIR:-$R/sifs/images}
SWE=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
count() { docker images mlperf-swe-sif -q | wc -l; }
t0=$(date +%s)
before=$(count)
ls "$SIF_DIR"/*.sif | while read -r sif; do
  echo "$sif mlperf-swe-sif:$(basename "$sif" | tr -d '\n' | sha1sum | cut -c1-24)"
done | xargs -P "${PREWARM_JOBS:-16}" -L1 bash "$SWE/sif2docker.sh" >/dev/null
echo "prewarm $(hostname -s): images $before -> $(count) of $(ls "$SIF_DIR"/*.sif | wc -l) SIFs in $(( $(date +%s) - t0 )) s"
