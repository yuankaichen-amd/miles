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
# Docker sandboxes (sandbox_runtime=docker): Apptainer cannot start SIFs on these hosts.
if [ -f gym-ref/.patched ] && [ ! -f gym-ref/.patched-docker ]; then
  git -C gym-ref apply ${ROOT}/scripts/swe/gym_swe_agents_docker_sandbox.patch && touch gym-ref/.patched-docker
fi
echo "=== gym $(git -C gym-ref log -1 --format='%h') patched=$([ -f gym-ref/.patched ] && echo yes || echo NO)" \
  "docker=$([ -f gym-ref/.patched-docker ] && echo yes || echo NO)"
if [ ! -x tools/uv-bin/uv ]; then
  curl -sL https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-unknown-linux-gnu.tar.gz \
    | tar xz -C tools/uv-bin --strip-components=1
fi
export PATH=${WORK}/tools/uv-bin:$PATH UV_PYTHON_INSTALL_DIR=${WORK}/uv-python UV_CACHE_DIR=${WORK}/uv-cache
[ -x gym-ref/.venv/bin/python ] || (cd gym-ref && uv venv -q --python 3.12 .venv 2>&1 | tail -2)
# On the compute nodes uv's download of the antlr4 sdist arrives as non-gzip bytes ("Invalid gzip header") while
# curl gets the right file, so install that one package from a curl'd, hash-checked copy.
ANTLR=antlr4-python3-runtime-4.9.3.tar.gz
mkdir -p wheelhouse
[ -f wheelhouse/$ANTLR ] || curl -sL -o wheelhouse/$ANTLR \
  https://files.pythonhosted.org/packages/3e/38/7859ff46355f76f8d19459005ca000b6e7012f2f1ca597746cbcd1fbfe5e/$ANTLR
echo "f224469b4168294902bb1efa80a8bf7855f24c99aef99cbefc1bcd3cce77881b  wheelhouse/$ANTLR" | sha256sum -c - || rm -f wheelhouse/$ANTLR
env | grep -i _proxy | sed 's/=.*@/=<redacted>@/' | sort -u
curl -sI -H 'Accept-Encoding: gzip, br' \
  https://files.pythonhosted.org/packages/3e/38/7859ff46355f76f8d19459005ca000b6e7012f2f1ca597746cbcd1fbfe5e/$ANTLR \
  | grep -iE "^HTTP|content-(type|encoding|length)|via|server"
if ! gym-ref/.venv/bin/python -c "import nemo_gym" 2>/dev/null; then
  (cd gym-ref && uv sync --python .venv/bin/python 2>&1 | tail -3)
fi
if ! gym-ref/.venv/bin/python -c "import nemo_gym" 2>/dev/null; then
  echo "--- uv sync failed; installing the locked requirements with pip"
  (cd gym-ref && uv venv -q --seed --python 3.12 .venv --allow-existing 2>&1 | tail -2 &&
    uv export --frozen --no-emit-project --no-hashes -o /tmp/gym-req.txt >/dev/null &&
    .venv/bin/python -m pip install -q ../wheelhouse/$ANTLR 2>&1 | tail -2 &&
    .venv/bin/python -m pip install -q -r /tmp/gym-req.txt 2>&1 | tail -4 &&
    .venv/bin/python -m pip install -q --no-deps -e . 2>&1 | tail -2)
fi
gym-ref/.venv/bin/python -c "import antlr4, hydra; print('antlr4/hydra ok')" 2>&1 | tail -1
gym-ref/.venv/bin/python -c "import nemo_gym; print('gym import ok')" 2>&1 | tail -1
ls gym-ref/.venv/bin | grep -E "^(gym|ray|ng_)" | head

echo "=== apptainer"; apptainer --version
# We are not in /etc/subuid, so --fakeroot is a root-mapped namespace plus the fakeroot command, whose host
# libfakeroot needs glibc 2.38 and fails inside the SIFs. An Ubuntu 18.04 fakeroot (glibc 2.27) runs in all of them;
# start_gym.sh and gym_worker.sh put it first on PATH.
FR=${WORK}/tools/fakeroot-bionic
if [ ! -x $FR/usr/bin/fakeroot ]; then
  docker run --rm -v ${WORK}/tools:/out ubuntu:18.04 bash -c "cd /tmp && apt-get update -qq >/dev/null &&
    apt-get download -qq fakeroot libfakeroot && mkdir -p /out/fakeroot-bionic &&
    for d in *.deb; do dpkg-deb -x \$d /out/fakeroot-bionic; done && chown -R $(id -u):$(id -g) /out/fakeroot-bionic"
  sed -i -E "/^(FAKEROOT_PREFIX|FAKEROOT_BINDIR|PATHS|FAKED)=/ s#/usr/#$FR/usr/#g" $FR/usr/bin/fakeroot-sysv
  ln -sf fakeroot-sysv $FR/usr/bin/fakeroot; ln -sf faked-sysv $FR/usr/bin/faked
fi
grep -E "^(FAKEROOT_BINDIR|PATHS|FAKED)=" $FR/usr/bin/fakeroot-sysv
SIF=$(ls ${ROOT}/sifs/images/*.sif 2>/dev/null | head -1)
if [ -n "$SIF" ]; then
  echo "--- fakeroot bionic"
  PATH=$FR/usr/bin:$PATH APPTAINER_FAKEROOT=1 apptainer exec --no-mount home "$SIF" \
    bash -c 'id; ldd --version | head -1; su root -c "echo su ok" </dev/null' 2>&1 | tail -5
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
