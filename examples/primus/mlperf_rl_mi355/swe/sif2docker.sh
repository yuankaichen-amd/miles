#!/bin/bash
# Import an R2E-Gym task SIF as a Docker image on this node (Docker's data root is the node's NVMe), for Gym's
# sandbox_runtime=docker: Apptainer cannot start SIFs on these hosts (no user namespaces, no setuid starter).
# Idempotent; concurrent callers for one image wait on a single import.
# usage: sif2docker.sh <sif> <image>
set -euo pipefail
sif=$1 image=$2
docker image inspect "$image" >/dev/null 2>&1 && exit 0
W=${SIF2DOCKER_WORK:-/mnt/m2m_nobackup/${USER}/sif2docker}
mkdir -p "$W/locks"
exec 9>"$W/locks/${image//[:\/]/_}.lock"
flock 9
docker image inspect "$image" >/dev/null 2>&1 && exit 0
tmp=$(mktemp -d "$W/rootfs.XXXXXX")
trap 'rm -rf "$tmp" "$tmp.sqfs"' EXIT
part=$(apptainer sif list "$sif" | awk '/Squashfs/{print $1; exit}')
apptainer sif dump "$part" "$sif" >"$tmp.sqfs"
/usr/libexec/apptainer/bin/unsquashfs -q -no-progress -f -d "$tmp/root" "$tmp.sqfs" >/dev/null
rm -f "$tmp.sqfs"
# unsquashfs as a normal user owns every file by that user; the sandboxes run as root (as under fakeroot).
tar -C "$tmp/root" --numeric-owner --owner=0 --group=0 -c . \
  | docker import --message "$(basename "$sif")" - "$image" >/dev/null
echo "sif2docker: $(basename "$sif") -> $image"
