#!/bin/bash
#SBATCH --job-name=mlperf-rl-setup
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --time=06:00:00
#SBATCH --open-mode=append
#SBATCH --output=/shared_nfs/yuankach/mlperf-rl/logs/setup-%j.out
# One-time software setup on NFS (each step is skipped once done):
#   Primus (pinned to the MI300-validated commit) + the Qwen3.5-397B preset, Infera + nats-py, a gfx950 Primus-Turbo
#   wheel built in the run image, NeMo Gym at the reference pin with the policy_base_url patch and its uv venv on the
#   host (where Apptainer runs the SIFs), and a fakeroot Apptainer check.
set -uo pipefail
source /shared_nfs/yuankach/mlperf-rl/scripts/env.sh
guard_resubmit ${ROOT}/scripts/setup.sbatch
echo "=== start $(date -u) on $(hostname)"
mkdir -p ${WORK} ${ROOT}/wheels ${WORK}/tools/uv-bin
cd ${WORK}

PRIMUS_COMMIT=${PRIMUS_COMMIT:-ee96b2d65}
[ -d Primus/.git ] || git clone -q https://github.com/AMD-AGI/Primus.git Primus
git -C Primus fetch -q origin && git -C Primus checkout -q ${PRIMUS_COMMIT} && git -C Primus submodule update -q --init --recursive
P=Primus/primus/configs/models/megatron/qwen3_5_397B_A17B.yaml
[ -f $P ] || cp ${ROOT}/scripts/primus_models/qwen3_5_397B_A17B.yaml $P
echo "=== primus $(git -C Primus log -1 --format='%h %ci')"

[ -d Infera/.git ] || git clone -q https://github.com/AMD-AGI/Infera.git Infera
git -C Infera checkout -q 8c2b9eaec && echo "=== infera $(git -C Infera log -1 --format='%h %ci')"

GYM_COMMIT=610a08ab
if [ ! -f gym-ref/.patched ]; then
  [ -d gym-ref/.git ] || git clone -q https://github.com/NVIDIA-NeMo/Gym.git gym-ref
  git -C gym-ref checkout -q ${GYM_COMMIT} && git -C gym-ref apply ${ROOT}/scripts/swe/gym_swe_agents_policy_base_url.patch \
    && touch gym-ref/.patched
fi
echo "=== gym $(git -C gym-ref log -1 --format='%h') patched=$([ -f gym-ref/.patched ] && echo yes || echo NO)"
if [ ! -x tools/uv-bin/uv ]; then
  curl -sL https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-unknown-linux-gnu.tar.gz \
    | tar xz -C tools/uv-bin --strip-components=1
fi
export PATH=${WORK}/tools/uv-bin:$PATH UV_PYTHON_INSTALL_DIR=${WORK}/uv-python UV_CACHE_DIR=${WORK}/uv-cache
[ -x gym-ref/.venv/bin/python ] || (cd gym-ref && uv venv -q --python 3.12 .venv 2>&1 | tail -2)
for try in 1 2 3; do
  gym-ref/.venv/bin/python -c "import nemo_gym" 2>/dev/null && break
  (cd gym-ref && uv sync --python .venv/bin/python 2>&1 | tail -12)
  # A truncated sdist in the shared cache fails every later sync with "Invalid gzip header".
  uv cache clean antlr4-python3-runtime 2>&1 | tail -1
done
gym-ref/.venv/bin/python -c "import nemo_gym; print('gym import ok')" 2>&1 | tail -1
ls gym-ref/.venv/bin | grep -E "^(gym|ray|ng_)" | head

echo "=== apptainer"; apptainer --version
SIF=$(ls ${ROOT}/sifs/images/*.sif 2>/dev/null | head -1)
if [ -n "$SIF" ]; then
  for mode in "" "--ignore-fakeroot-command"; do
    echo "--- fakeroot ${mode:-default}"
    APPTAINER_FAKEROOT=1 apptainer exec ${mode} --no-mount home "$SIF" bash -c 'id; python --version; su root -c "echo su ok" </dev/null' 2>&1 | tail -4
  done
fi
[ "${SETUP_ONLY:-}" = gym ] && { guard_done; echo "=== done (gym only) $(date -u)"; exit 0; }

echo "=== container: nats-py + Primus-Turbo wheel"
docker image inspect ${IMAGE} >/dev/null 2>&1 || docker pull -q ${IMAGE}
docker run --rm --device=/dev/kfd --device=/dev/dri --group-add video --network=host \
  -v ${ROOT}:${ROOT} -e ROOT=${ROOT} -e WORK=${WORK} ${IMAGE} bash -c '
  set -x
  [ -d $WORK/infera-deps/nats ] || pip install -q --target $WORK/infera-deps nats-py
  pip list 2>/dev/null | grep -i -E "aiter|flydsl"
  if ! ls $ROOT/wheels/primus_turbo-0.8.0*.whl >/dev/null 2>&1; then
    cd /tmp && GPU_ARCHS=gfx950 PYTORCH_ROCM_ARCH=gfx950 MAX_JOBS=128 pip wheel --no-build-isolation --no-deps \
      "primus-turbo[pytorch]==0.8.0" --extra-index-url https://amd-agi.github.io/Primus-Turbo/simple/ -w $ROOT/wheels 2>&1 | tail -5
  fi
  ls -la $ROOT/wheels
  pip install -q --no-deps $ROOT/wheels/primus_turbo-0.8.0*.whl && python3 -c "
import torch, primus_turbo.pytorch as turbo
a = torch.randn(128, 256, dtype=torch.bfloat16, device=\"cuda\"); b = torch.randn(256, 512, dtype=torch.bfloat16, device=\"cuda\")
print(\"turbo gemm ok\", (turbo.ops.gemm(a, b) - a @ b).abs().max().item())"'
guard_done
echo "=== done $(date -u)"
