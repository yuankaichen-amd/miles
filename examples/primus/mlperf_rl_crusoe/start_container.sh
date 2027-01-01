#!/bin/bash
# One task per node: start the run container with the branch's Miles + pinned Primus mounted over the image, install
# the gfx950 Primus-Turbo wheel (setup.sbatch builds it) and apply patches/.
set -euo pipefail
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/env.sh"
mkdir -p ${LOCAL_ROOT}/triton_cache ${LOCAL_ROOT}/primus ${LOCAL_ROOT}/models
# Docker Hub rate-limits pulls (429) on this cluster: fall back to the copy on NFS (docker save | zstd).
IMAGE_TAR=${IMAGE_TAR:-${ROOT}/images/$(tr '/:' '_' <<<"${IMAGE#*/}").tar.zst}
if ! docker image inspect ${IMAGE} >/dev/null 2>&1; then
  if ! docker pull -q ${IMAGE} >/dev/null 2>&1; then
    [ -f "${IMAGE_TAR}" ] || { echo "$(hostname): no ${IMAGE}, pull failed and ${IMAGE_TAR} is missing" >&2; exit 1; }
    t0=$(date +%s); zstd -dc -T8 "${IMAGE_TAR}" | docker load -q >/dev/null
    echo "$(hostname): loaded ${IMAGE} from NFS in $(( $(date +%s) - t0 ))s"
  fi
fi
docker rm -f ${CNAME} >/dev/null 2>&1 || true
# The image's ionic (Pollara) userspace library is older than the host driver: RDMA sends then fail with
# IBV_WC_RETRY_EXC_ERR (vendor_err 11). Bind the host's library over the image's file, as the rl360 runtime does.
IONIC_MOUNTS=()
HOST_IONIC=$(readlink -f /usr/lib/x86_64-linux-gnu/libionic.so.1 2>/dev/null || true)
IMG_IONIC=$(docker run --rm --entrypoint readlink ${IMAGE} -f /usr/lib/x86_64-linux-gnu/libionic.so.1 2>/dev/null || true)
[ -f "${HOST_IONIC}" ] && [ -n "${IMG_IONIC}" ] && IONIC_MOUNTS+=(-v "${HOST_IONIC}:${IMG_IONIC}:ro")
echo "ionic: host ${HOST_IONIC:-none} over image ${IMG_IONIC:-none}"
docker run -d --name ${CNAME} --user root \
  --device=/dev/kfd --device=/dev/dri --group-add video --group-add render \
  --device=/dev/infiniband --cap-add=IPC_LOCK --ulimit memlock=-1 --ulimit nofile=1048576:1048576 \
  --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
  --ipc=host --network=host --shm-size=64G \
  -v ${ROOT}:${ROOT} -v ${LOCAL_ROOT}:${LOCAL_ROOT} "${IONIC_MOUNTS[@]}" \
  -e PYTHONPATH=${MILES_DIR}:${MEGATRON_DIR}:${PRIMUS_DIR}:${SGLANG_DIR} \
  -e PRIMUS_PATH=${PRIMUS_DIR} -e PRIMUS_WORKSPACE=${LOCAL_ROOT}/primus \
  -e TRITON_CACHE_DIR=${LOCAL_ROOT}/triton_cache -e HF_HOME=${ROOT}/hf_home \
  -e TURBO_PYTHONPATH=${TURBO_PYTHONPATH} \
  ${IMAGE} sleep infinity >/dev/null
# aiter JIT-builds its batch-prefill attention kernels on first use, stalling an engine for ~2 min each mid-rollout.
# AITER_PREBUILT holds them built once in this image (same aiter commit); an empty folder or none builds as before.
AITER_PREBUILT=${AITER_PREBUILT:-${ROOT}/aiter-jit-prebuilt}
docker exec ${CNAME} bash -c "python3 --version
  ls ${AITER_PREBUILT}/*.so >/dev/null 2>&1 && cp -np ${AITER_PREBUILT}/*.so /sgl-workspace/aiter/aiter/jit/ && echo aiter prebuilt: \$(ls ${AITER_PREBUILT} | wc -l) kernels
  pip install -q --no-deps \$(ls ${ROOT}/wheels/primus_turbo-*.whl | tail -1) 2>&1 | tail -1
  python3 ${SCRIPTS}/patches/fla_autotune_nb.py
  python3 ${SCRIPTS}/patches/sglang_update_traceback.py
  python3 ${SCRIPTS}/patches/sglang_mxfp8_experts.py
  ls -l /usr/lib/x86_64-linux-gnu/libionic.so.1
  python3 -c 'import miles,primus,primus_turbo;print(\"miles\",miles.__path__);print(\"primus\",primus.__path__);print(\"turbo ok\")'" \
  2>&1 | sed "s/^/[$(hostname)] /"
