#!/bin/bash
# Start the NeMo Gym swe_agents server (OpenHands CodeActAgent on R2E-Gym, reference MLPerf settings) on this node's
# host, where Apptainer runs the per-task SIFs. Its own Ray head uses non-default ports so it can share the node with
# the Miles container's Ray (host networking). Each rollout is a 1-CPU Ray task, so GYM_RAY_CPUS caps the concurrent
# episodes on this node; Ray prestarts about one worker (~45 threads) per CPU.
# env: GYM_DIR (Gym checkout with the policy_base_url patch), GYM_PORT, GYM_CONCURRENCY, POLICY_BASE_URL
# (only used by the idle model-server entry), SWE_POLICY_MODEL_NAME, SWE_DATA (task JSONL).
set -euo pipefail
R=/shared_inference/yuankach/mlperf-rl
G=${GYM_DIR:-$R/work/gym-ref}
export PATH=$R/work/tools/uv-bin:$G/.venv/bin:$PATH UV_PYTHON_INSTALL_DIR=$R/work/uv-python UV_CACHE_DIR=$R/work/uv-cache
cd $G
# Slurm exports ROCR_VISIBLE_DEVICES, which Ray rejects; Gym uses no GPUs.
unset ROCR_VISIBLE_DEVICES
# The soft per-user process limit (2000 threads) is below what Ray on a 224-core node plus the sandboxes need.
ulimit -Su $(ulimit -Hu)
# Run the sandboxes as fakeroot (uid 0, HOME=/root), as OpenHands expects: as the host user, its `su root -` bash
# session waits for a password and HOME (unmounted via --no-mount home) does not exist. Ray workers inherit this.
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
ray start --head --port 6390 --dashboard-port 8270 --ray-client-server-port 23011 \
  --min-worker-port 24000 --max-worker-port 24999 --dashboard-agent-listen-port 52375 --num-gpus 0 \
  --num-cpus ${GYM_RAY_CPUS:-32} \
  --disable-usage-stats --temp-dir /tmp/ray-gym >/dev/null
IP=$(hostname -I | awk '{print $1}')

cat > env.yaml <<EOF
policy_base_url: ${POLICY_BASE_URL:-http://localhost:9/v1}
policy_api_key: dummy
policy_model_name: ${SWE_POLICY_MODEL_NAME:-policy}
default_host: 0.0.0.0
ray_head_node_address: ${IP}:6390
EOF

SWE_DATA=${SWE_DATA:-$R/data/benchmark-r2e-gym-easy/benchmark_r2e_gym_easy_train.jsonl}
A=responses_api_agents.swe_agents
OVR=()
for agent in swe_agents_train swe_agents_val; do
  OVR+=("++${agent}.${A}.agent_framework_commit=0d766ad06b2be64a42e6f0175b9ebcc4a06599d9"
        "++${agent}.${A}.agent_max_turns=30"
        "++${agent}.${A}.swebench_agent_timeout=1800"
        "++${agent}.${A}.swebench_tests_timeout=60"
        "++${agent}.${A}.command_exec_timeout=60"
        "++${agent}.${A}.concurrency=${GYM_CONCURRENCY:-32}"
        "++${agent}.${A}.container_formatter=['$R/sifs/images/{instance_id}.sif']"
        "++${agent}.${A}.dataset_path=${SWE_DATA}")
done
OVR+=("++swe_agents_train.${A}.port=${GYM_PORT:-12000}" "++swe_agents_val.${A}.port=$(( ${GYM_PORT:-12000} + 1 ))")

exec gym env start \
  --config responses_api_agents/swe_agents/configs/swebench_openhands_training.yaml \
  --model-type vllm_model "${OVR[@]}"
