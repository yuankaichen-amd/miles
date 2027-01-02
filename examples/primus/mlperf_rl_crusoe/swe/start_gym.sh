#!/bin/bash
# Start the NeMo Gym swe_agents server (OpenHands CodeActAgent on R2E-Gym, reference MLPerf settings) on this node's
# host, where Apptainer runs the per-task SIFs. Its own Ray head uses non-default ports so it can share the node with
# the Miles container's Ray (host networking). Each rollout is a 1-CPU Ray task, so GYM_RAY_CPUS caps the concurrent
# episodes on this node; Ray prestarts about one worker (~45 threads) per CPU.
# env: GYM_DIR (Gym checkout: yuankaichen-amd/Gym cursor/crusoe-docker-sandbox-64e3), GYM_PORT, GYM_CONCURRENCY,
# POLICY_BASE_URL (only used by the idle model-server entry), SWE_POLICY_MODEL_NAME, SWE_DATA (task JSONL),
# EPISODE_TIMING_TSV (per-episode phase timings, one row per episode).
set -euo pipefail
R=/shared_nfs/yuankach/mlperf-rl
G=${GYM_DIR:-$R/work/gym-ref}
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../env.sh"
# Each Gym server builds its own venv with uv at startup.
use_pypi
export PATH=$R/work/tools/uv-bin:$G/.venv/bin:$PATH UV_PYTHON_INSTALL_DIR=$R/work/uv-python UV_CACHE_DIR=$R/work/uv-cache
cd $G
# Slurm exports ROCR_VISIBLE_DEVICES, which Ray rejects; Gym uses no GPUs.
unset ROCR_VISIBLE_DEVICES
# The soft per-user process limit (2000 threads) is below what Ray on a 224-core node plus the sandboxes need.
ulimit -Su $(ulimit -Hu)
# SWE_SANDBOX=docker (default): Apptainer cannot start SIFs on these hosts (no unprivileged user namespaces, no
# setuid starter), so each episode runs the task SIF as a Docker image imported by sif2docker.sh on first use, as
# root (OpenHands expects uid 0 and HOME=/root). See docker_sandbox.md for the differences from the reference.
SWE_SANDBOX=${SWE_SANDBOX:-docker}
# ~30 episodes share a node's few Ray CPUs, and a worker imports Gym from NFS: under checkpoint-write load more than
# CPU-count workers start at once and take over Ray's 60 s to register, failing the /run with a 500.
export RAY_worker_maximum_startup_concurrency=64 RAY_worker_register_timeout_seconds=600
# Spur caps a job's tasks (threads) per node at 60416 (pids.max of /spur/job_<id>_1), far below ulimit -u; FR1's eval
# burst at concurrency 1536 hit it and pthread_create failed. Ray workers orchestrate only (sandboxes run under
# dockerd's cgroup), so host-sized BLAS/OpenMP/tokenizer pools in every worker are pure thread cost.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
if [ "$SWE_SANDBOX" = apptainer ]; then
  # Fakeroot (uid 0, HOME=/root); Ray workers inherit this. The host's fakeroot needs glibc 2.38, newer than the
  # SIFs; setup.sbatch extracts an Ubuntu 18.04 one.
  export APPTAINER_FAKEROOT=1
  [ -x $R/work/tools/fakeroot-bionic/usr/bin/fakeroot ] && export PATH=$R/work/tools/fakeroot-bionic/usr/bin:$PATH
else
  unset APPTAINER_FAKEROOT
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
        "++${agent}.${A}.dataset_path=${SWE_DATA}"
        "++${agent}.${A}.sandbox_runtime=${SWE_SANDBOX}"
        "++${agent}.${A}.docker_prepare_script=${SCRIPTS}/swe/sif2docker.sh")
  [ -n "${EPISODE_TIMING_TSV:-}" ] && OVR+=("++${agent}.${A}.episode_timing_tsv=${EPISODE_TIMING_TSV}")
done
OVR+=("++swe_agents_train.${A}.port=${GYM_PORT:-12000}" "++swe_agents_val.${A}.port=$(( ${GYM_PORT:-12000} + 1 ))")

exec gym env start \
  --config responses_api_agents/swe_agents/configs/swebench_openhands_training.yaml \
  --model-type vllm_model "${OVR[@]}"
