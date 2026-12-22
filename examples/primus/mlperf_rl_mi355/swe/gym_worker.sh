#!/bin/bash
# Join this node's host to the NeMo Gym Ray cluster started by start_gym.sh on GYM_HEAD, so swe_agents episodes
# (Docker sandboxes by default, see start_gym.sh) also run here. Episodes are Ray tasks of 0.1 CPU with SPREAD scheduling, so
# GYM_WORKER_CPUS * 10 caps the concurrent episodes on this node. Blocks while the worker runs.
# env: GYM_HEAD (head node IP), GYM_WORKER_CPUS (default 7: 70 episodes), GYM_DIR
set -euo pipefail
R=/shared_nfs/yuankach/mlperf-rl
G=${GYM_DIR:-$R/work/gym-ref}
source $R/scripts/env.sh
use_pypi
export PATH=$G/.venv/bin:$PATH
unset ROCR_VISIBLE_DEVICES
ulimit -Su $(ulimit -Hu)
# Same sandbox setup as start_gym.sh: Ray task processes inherit it from this raylet.
if [ "${SWE_SANDBOX:-docker}" = apptainer ]; then
  export APPTAINER_FAKEROOT=1
  [ -x $R/work/tools/fakeroot-bionic/usr/bin/fakeroot ] && export PATH=$R/work/tools/fakeroot-bionic/usr/bin:$PATH
else
  unset APPTAINER_FAKEROOT
fi
ray stop --force >/dev/null 2>&1 || true
until timeout 2 bash -c "exec 3<>/dev/tcp/${GYM_HEAD}/6390" 2>/dev/null; do sleep 5; done
exec ray start --address "${GYM_HEAD}:6390" --num-gpus 0 --num-cpus "${GYM_WORKER_CPUS:-7}" \
  --min-worker-port 24000 --max-worker-port 24999 --dashboard-agent-listen-port 52375 \
  --disable-usage-stats --block
