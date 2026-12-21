#!/bin/bash
# One task per node: start the run container with the branch's Miles + pinned Primus mounted over the image, install
# the gfx950 Primus-Turbo wheel (setup.sbatch builds it) and apply patches/.
set -euo pipefail
source /shared_nfs/yuankach/mlperf-rl/scripts/env.sh
mkdir -p ${LOCAL_ROOT}/triton_cache ${LOCAL_ROOT}/primus ${LOCAL_ROOT}/models
docker image inspect ${IMAGE} >/dev/null 2>&1 || docker pull -q ${IMAGE} >/dev/null
docker rm -f ${CNAME} >/dev/null 2>&1 || true
# The ionic (Pollara) verbs provider comes from the host so RCCL in the container can open the NICs.
IONIC_MOUNTS=()
for f in /etc/libibverbs.d/ionic.driver /usr/lib/x86_64-linux-gnu/libibverbs/libionic-rdmav*.so \
  /usr/lib/x86_64-linux-gnu/libionic.so*; do
  [ -e "$f" ] && IONIC_MOUNTS+=(-v "$f:$f:ro")
done
docker run -d --name ${CNAME} --user root \
  --device=/dev/kfd --device=/dev/dri --group-add video --group-add render \
  --device=/dev/infiniband --cap-add=IPC_LOCK --ulimit memlock=-1 \
  --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
  --ipc=host --network=host --shm-size=64G \
  -v ${ROOT}:${ROOT} -v ${LOCAL_ROOT}:${LOCAL_ROOT} "${IONIC_MOUNTS[@]}" \
  -e PYTHONPATH=${MILES_DIR}:${MEGATRON_DIR}:${PRIMUS_DIR}:${SGLANG_DIR} \
  -e PRIMUS_PATH=${PRIMUS_DIR} -e PRIMUS_WORKSPACE=${LOCAL_ROOT}/primus \
  -e TRITON_CACHE_DIR=${LOCAL_ROOT}/triton_cache -e HF_HOME=${ROOT}/hf_home \
  -e TURBO_PYTHONPATH=${TURBO_PYTHONPATH} \
  ${IMAGE} sleep infinity >/dev/null
docker exec ${CNAME} bash -c "python3 --version
  pip install -q --no-deps \$(ls ${ROOT}/wheels/primus_turbo-*.whl | tail -1) 2>&1 | tail -1
  python3 ${ROOT}/scripts/patches/fla_autotune_nb.py
  python3 ${ROOT}/scripts/patches/sglang_update_traceback.py
  ls /etc/libibverbs.d/ | grep -c ionic | sed 's/^/ionic verbs providers: /'
  python3 -c 'import miles,primus,primus_turbo;print(\"miles\",miles.__path__);print(\"primus\",primus.__path__);print(\"turbo ok\")'" \
  2>&1 | sed "s/^/[$(hostname)] /"
