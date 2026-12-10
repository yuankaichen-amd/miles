#!/bin/bash
# Crusoe (MI355X) node prep for the Qwen4-35B-A3B RL, run on the node host (srun --overlap into
# an allocation): load the image if the node lacks it, start the container, stage the HF checkpoint to NVMe.
#   CNAME    container name (qwen4_rl)
#   IMAGE    rocm/sgl-dev:miles-rocm10-mi35x-20261210; IMAGE_TAR is loaded when the node does not have it
#   HF_SRC   shared HF checkpoint (waits for its .complete marker); staged to ${LOCAL}/Qwen4-35B-A3B
set -euo pipefail
CNAME=${CNAME:-qwen4_rl}
IMAGE=${IMAGE:-rocm/sgl-dev:miles-rocm10-mi35x-20261210}
IMAGE_TAR=${IMAGE_TAR:-/shared_nfs/yuankach/glm53/images/sgl-dev_miles-rocm10-mi35x-20261210.tar.zst}
HF_SRC=${HF_SRC-/shared_nfs/yuankach/models/Qwen4-35B-A3B}
LOCAL=${LOCAL:-/mnt/m2m_nobackup/yuankach/qwen4}

echo "== $(date -u +%FT%TZ) $(hostname)"
rocm-smi --showpids 2>/dev/null | grep -E "^[0-9]+ " && { echo "foreign GPU processes on this node"; exit 1; }
if ! docker image inspect "${IMAGE}" >/dev/null 2>&1; then
  echo "loading ${IMAGE_TAR}"
  ( flock 9; docker image inspect "${IMAGE}" >/dev/null 2>&1 || zstd -dc -T8 "${IMAGE_TAR}" | docker load ) 9>/tmp/qwen4_image_load.lock
fi
if ! docker inspect -f '{{.State.Running}}' "${CNAME}" 2>/dev/null | grep -q true; then
  docker rm -f "${CNAME}" >/dev/null 2>&1 || true
  mkdir -p "${LOCAL}"
  IB=()
  [ -d /dev/infiniband ] && IB=(--device=/dev/infiniband --cap-add=IPC_LOCK --ulimit memlock=-1)
  docker run -d --name "${CNAME}" --user root \
    --device=/dev/kfd --device=/dev/dri --group-add video --group-add render "${IB[@]}" \
    --cap-add=SYS_PTRACE --security-opt seccomp=unconfined --ipc=host --network=host --shm-size=64G \
    -v /shared_nfs:/shared_nfs -v "${LOCAL}:${LOCAL}" "${IMAGE}" sleep infinity
  # Stale aiter JIT locks in the image make the first SGLang start hang.
  docker exec "${CNAME}" bash -c "find /sgl-workspace/aiter/aiter/jit /root/.aiter -name 'lock*' -type f -delete 2>/dev/null; true"
fi

[ -n "${HF_SRC}" ] || { echo "== $(date -u +%FT%TZ) container ${CNAME} up (no checkpoint staged)"; exit 0; }
until [ -f "${HF_SRC}/.complete" ]; do echo "waiting for ${HF_SRC}/.complete"; sleep 60; done
STAGED=${LOCAL}/$(basename "${HF_SRC}")
mkdir -p "${STAGED}"
( cd "${HF_SRC}" && find . -mindepth 1 -type d ! -path './.*' -exec mkdir -p "${STAGED}/{}" \; \
  && find . -type f ! -path './.*' -printf '%P\n' | xargs -P 16 -I{} sh -c \
  '[ -f "$1/{}" ] && [ "$(stat -c %s "{}")" = "$(stat -c %s "$1/{}")" ] || cp "{}" "$1/{}"' _ "${STAGED}" )
echo "== $(date -u +%FT%TZ) staged $(du -sh "${STAGED}" | cut -f1) to ${STAGED}; container ${CNAME} up"
