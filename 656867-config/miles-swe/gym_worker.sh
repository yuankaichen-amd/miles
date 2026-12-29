#!/bin/bash
# Join this node's host to the NeMo Gym Ray cluster started by start_gym.sh on GYM_HEAD, so swe_agents episodes
# (Apptainer sandboxes) also run here. Episodes are Ray tasks of 0.1 CPU with SPREAD scheduling, so
# GYM_WORKER_CPUS * 10 caps the concurrent episodes on this node. Blocks while the worker runs.
# env: GYM_HEAD (head node IP), GYM_WORKER_CPUS (default 7: 70 episodes), GYM_DIR
set -euo pipefail
R=/shared_inference/yuankach/mlperf-rl
G=${GYM_DIR:-$R/work/gym-ref}
export PATH=$G/.venv/bin:$PATH
unset ROCR_VISIBLE_DEVICES
ulimit -Su $(ulimit -Hu)
# Same sandbox setup as start_gym.sh: Ray task processes inherit it from this raylet.
export APPTAINER_FAKEROOT=1
# ~30 episodes share a node's few Ray CPUs, and a worker imports Gym from NFS: under checkpoint-write load more than
# CPU-count workers start at once and take over Ray's 60 s to register, failing the /run with a 500.
export RAY_worker_maximum_startup_concurrency=64 RAY_worker_register_timeout_seconds=600
# Fakeroot puts libfakeroot in /.singularity.d/libs, so each sandbox start runs `ldconfig -Nv | sed` to build
# LD_LIBRARY_PATH, and Apptainer kills it after a fixed 1 min under checkpoint-save load, failing the episode with no
# model call. Passing the value it computes (the same for every R2E-Gym SIF) skips that step.
export APPTAINERENV_LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu/libfakeroot:/usr/local/lib:/lib/x86_64-linux-gnu:/lib
# Each sandbox starts two OpenHands Python processes that import from the read-only OpenHands and miniforge3 trees;
# from NFS, ~500 concurrent starts make the runtime connect take minutes. Gym binds this node-local copy instead.
OH_SETUP_TAR=${OH_SETUP_TAR:-$R/sifs/oh_setup.tar}
if [ -s "$OH_SETUP_TAR" ]; then
  L=/tmp/oh_local_$(id -u); rm -rf $L; mkdir -p $L
  if tar -C $L -xf $OH_SETUP_TAR && mkdir -p $L/OpenHands/evaluation/oh $L/OpenHands/.eval_sessions $L/OpenHands/logs; then
    export NG_OPENHANDS_LOCAL_SETUP_DIR=$L
  fi
fi
ray stop --force >/dev/null 2>&1 || true
until timeout 2 bash -c "exec 3<>/dev/tcp/${GYM_HEAD}/6390" 2>/dev/null; do sleep 5; done
exec ray start --address "${GYM_HEAD}:6390" --num-gpus 0 --num-cpus "${GYM_WORKER_CPUS:-7}" \
  --min-worker-port 24000 --max-worker-port 24999 --dashboard-agent-listen-port 52375 \
  --disable-usage-stats --block
