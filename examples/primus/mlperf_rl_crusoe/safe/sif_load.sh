#!/bin/bash
# Gym's docker_prepare_script inside Primus-SaFE pods (safe_entry.sh sets DOCKER_PREPARE): sif2docker.sh needs
# Apptainer and `docker import`, which the pods lack, so load the image prep_safe.sh converted from the same SIF
# instead. Idempotent; concurrent callers for one image wait on a single load. A missing archive fails the episode
# and is logged to $SIF_DOCKER_DIR/missing.tsv.
# usage: sif_load.sh <sif> <image>   (image: mlperf-swe-sif:<sha1(basename sif)[:24]>)
set -euo pipefail
sif=$1 image=$2
docker image inspect "$image" >/dev/null 2>&1 && exit 0
D=${SIF_DOCKER_DIR:-/shared_nfs/yuankach/mlperf-rl/sif-docker}
name=${image//[:\/]/_}
mkdir -p /tmp/sif-load-locks
exec 9>"/tmp/sif-load-locks/$name.lock"
flock 9
docker image inspect "$image" >/dev/null 2>&1 && exit 0
if [ ! -s "$D/$name.tar.gz" ]; then
  echo "$(date -u +%FT%TZ) $(hostname -s) $(basename "$sif") $image" >> "$D/missing.tsv"
  echo "sif_load: no $D/$name.tar.gz for $(basename "$sif")" >&2
  exit 1
fi
docker load -q -i "$D/$name.tar.gz" >/dev/null
docker image inspect "$image" >/dev/null
echo "sif_load: $(basename "$sif") -> $image"
