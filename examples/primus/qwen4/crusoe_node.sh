#!/bin/bash
# Crusoe (MI355X) node prep for the Qwen4-35B-A3B RL, run on the node host (srun --overlap into
# an allocation): load the image if the node lacks it, start the container, stage the HF checkpoint to NVMe.
#   CNAME    container name (qwen4_rl)
#   IMAGE    rocm/sgl-dev:miles-rocm10-mi35x-20261210; IMAGE_TAR is loaded when the node does not have it,
#            else IMAGE_DIGEST (the digest the image gate checked) is pulled and tagged
#   HF_SRC   shared HF checkpoint (waits for its .complete marker); staged to ${LOCAL}/Qwen4-35B-A3B
#   SGLANG_OVERLAY qwen4 parser + Qwen4-Exp loader overlay for SGLang 3e3f514 (idempotent; needed by smoke B's
#                  qwen4 reasoning and tool parsers, applied for smoke A too so both serve the same model; empty skips)
#   TOKENIZER_SRC  Qwen4 meta dir (rev c93e56b8, tokenizer_config.json with the Qwen4Tokenizer auto_map)
set -euo pipefail
CNAME=${CNAME:-qwen4_rl}
IMAGE=${IMAGE:-rocm/sgl-dev:miles-rocm10-mi35x-20261210}
IMAGE_DIGEST=${IMAGE_DIGEST:-rocm/sgl-dev@sha256:5b536fdcb9274815ddf095e9e238eea0ff7eb297e7a9b305a1d1bfc820a4ff0d}
IMAGE_TAR=${IMAGE_TAR:-/shared_nfs/yuankach/glm53/images/sgl-dev_miles-rocm10-mi35x-20261210.tar.zst}
HF_SRC=${HF_SRC-/shared_nfs/yuankach/models/Qwen4-35B-A3B}
TOKENIZER_SRC=${TOKENIZER_SRC:-/shared_nfs/yuankach/models/Qwen4-35B-A3B-meta}
SGLANG_OVERLAY=${SGLANG_OVERLAY-/shared_nfs/yuankach/runs/qwen4-rollout/sglang-qwen4-overlay/apply.sh}
LOCAL=${LOCAL:-/mnt/m2m_nobackup/yuankach/qwen4}

echo "== $(date -u +%FT%TZ) $(hostname)"
rocm-smi --showpids 2>/dev/null | grep -E "^[0-9]+ " && { echo "foreign GPU processes on this node"; exit 1; }
if ! docker image inspect "${IMAGE}" >/dev/null 2>&1; then
  ( flock 9
    if docker image inspect "${IMAGE}" >/dev/null 2>&1; then :
    elif [ -f "${IMAGE_TAR}" ]; then echo "loading ${IMAGE_TAR}"; zstd -dc -T8 "${IMAGE_TAR}" | docker load
    else echo "${IMAGE_TAR} missing; pulling ${IMAGE_DIGEST}"
      timeout 3600 docker pull -q "${IMAGE_DIGEST}" && docker tag "${IMAGE_DIGEST}" "${IMAGE}"
    fi ) 9>/tmp/qwen4_image_load.lock
  docker image inspect "${IMAGE}" >/dev/null 2>&1 || { echo "image ${IMAGE} unavailable"; exit 1; }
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
if [ -n "${SGLANG_OVERLAY}" ]; then
  docker exec "${CNAME}" bash "${SGLANG_OVERLAY}" || { echo "SGLang qwen4 overlay failed"; exit 1; }
fi

[ -n "${HF_SRC}" ] || { echo "== $(date -u +%FT%TZ) container ${CNAME} up (no checkpoint staged)"; exit 0; }
until [ -f "${HF_SRC}/.complete" ]; do echo "waiting for ${HF_SRC}/.complete"; sleep 60; done
STAGED=${LOCAL}/$(basename "${HF_SRC}")
mkdir -p "${STAGED}"
( cd "${HF_SRC}" && find . -mindepth 1 -type d ! -path './.*' -exec mkdir -p "${STAGED}/{}" \; \
  && find . -type f ! -path './.*' -printf '%P\n' | xargs -P 16 -I{} sh -c \
  '[ -f "$1/{}" ] && [ "$(stat -c %s "{}")" = "$(stat -c %s "$1/{}")" ] || cp "{}" "$1/{}"' _ "${STAGED}" )
# The Crusoe download of the release is missing tokenizer_config.json (auto_map to Qwen4Tokenizer) and a few
# other non-weight files; add them from the meta dir, never replacing a checkpoint file.
( cd "${TOKENIZER_SRC}" && find . -type f ! -path './.*' -printf '%P\n' | while read -r f; do
    [ -e "${STAGED}/${f}" ] || { mkdir -p "$(dirname "${STAGED}/${f}")"; cp "${f}" "${STAGED}/${f}"; }
  done )
grep -q Qwen4Tokenizer "${STAGED}/tokenizer_config.json" || { echo "no Qwen4Tokenizer auto_map in ${STAGED}"; exit 1; }
echo "== $(date -u +%FT%TZ) staged $(du -sh "${STAGED}" | cut -f1) to ${STAGED}; container ${CNAME} up"
