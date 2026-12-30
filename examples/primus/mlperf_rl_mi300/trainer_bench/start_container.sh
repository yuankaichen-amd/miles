#!/bin/bash
# One task per node: the 656867 image with this Miles worktree (MILES_DIR) mounted over the image's.
set -euo pipefail
source /shared_inference/yuankach/mlperf-rl/scripts/env.sh
MILES_DIR=${ROOT}/work/miles-prof
mkdir -p ${LOCAL_ROOT}/triton_cache ${LOCAL_ROOT}/primus
docker image inspect ${IMAGE} >/dev/null 2>&1 || docker pull -q ${IMAGE} >/dev/null
docker ps -aq --filter name=^trainer_bench_ | xargs -r docker rm -f >/dev/null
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
docker exec ${CNAME} bash -c "pip install -q --no-deps ${TURBO_WHEEL} 2>&1 | grep -v notice; python3 ${ROOT}/scripts/patches/fla_cp_lds.py; python3 ${ROOT}/scripts/patches/fla_autotune_nb.py; which py-spy || true" 2>&1 | sed "s/^/[$(hostname)] /"
