#!/bin/bash
# One task per node: start the run container with the PR #4809 Miles + latest Primus mounted over the image.
set -euo pipefail
source /shared_inference/yuankach/mlperf-rl/scripts/env.sh
mkdir -p ${LOCAL_ROOT}/triton_cache ${LOCAL_ROOT}/primus
docker image inspect ${IMAGE} >/dev/null 2>&1 || docker pull -q ${IMAGE} >/dev/null
docker rm -f ${CNAME} >/dev/null 2>&1 || true
docker run -d --name ${CNAME} --user root \
  --device=/dev/kfd --device=/dev/dri --group-add video --group-add render \
  --device=/dev/infiniband --cap-add=IPC_LOCK --ulimit memlock=-1 \
  --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
  --ipc=host --network=host --shm-size=64G \
  -v ${ROOT}:${ROOT} -v /shared_inference/yuankach/glm53:/shared_inference/yuankach/glm53:ro \
  -v ${MODELS}:${MODELS}:ro -v ${LOCAL_ROOT}:${LOCAL_ROOT} \
  -e PYTHONPATH=${MILES_DIR}:${MEGATRON_DIR}:${PRIMUS_DIR}:${SGLANG_DIR} \
  -e PRIMUS_PATH=${PRIMUS_DIR} -e PRIMUS_WORKSPACE=${LOCAL_ROOT}/primus \
  -e TRITON_CACHE_DIR=${LOCAL_ROOT}/triton_cache -e HF_HOME=${ROOT}/hf_home \
  -e TURBO_PYTHONPATH=${TURBO_PYTHONPATH} \
  ${IMAGE} sleep infinity >/dev/null
docker exec ${CNAME} bash -c "python3 --version; pip install -q --no-deps ${TURBO_WHEEL} 2>&1 | tail -1; python3 ${ROOT}/scripts/patches/fla_cp_lds.py; python3 ${ROOT}/scripts/patches/fla_autotune_nb.py; python3 -c 'import miles,primus;print(\"miles\",miles.__file__);print(\"primus\",primus.__file__)'" 2>&1 | sed "s/^/[$(hostname)] /"
