# Shared settings for the MLPerf RL (Qwen3.5-397B) SWE run on the MI355X Crusoe cluster (Spur scheduler): the
# mlperf_rl_mi300 scripts of job 656867 on Crusoe's container, NIC and sandbox setup (from mlperf_rl_mi355).
export IMAGE=${IMAGE:-rocm/sgl-dev:miles-rocm10-mi35x-20261219}
export ROOT=/shared_nfs/yuankach/mlperf-rl
export WORK=${ROOT}/work
# This directory and the Miles checkout holding it, so that each worktree runs its own scripts and code.
export SCRIPTS=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
export MILES_DIR=$(readlink -f "${SCRIPTS}/../../..")
export INFERA_DIR=${INFERA_DIR:-${WORK}/Infera-5ec8029fc}
export PRIMUS_DIR=${WORK}/Primus
export MEGATRON_DIR=/root/Megatron-LM
export SGLANG_DIR=/sgl-workspace/sglang/python
export MODELS=${ROOT}/models
export HF_397B=${MODELS}/qwen35-397b-a17b
export DATA_DIR=${ROOT}/data/benchmark-r2e-gym-easy
# Primus-SaFE pods have no node NVMe mount: safe/safe_entry.sh points this at the pod's ephemeral storage.
export LOCAL_ROOT=${LOCAL_ROOT:-/mnt/m2m_nobackup/yuankach-mlperf}
# Empty: use the Primus-Turbo / flydsl that ship in the image.
export TURBO_WHEEL=${TURBO_WHEEL:-}
export TURBO_PYTHONPATH=${TURBO_PYTHONPATH:-}
# Inside a job the name always follows the job ID: a CNAME exported by the submitting shell would otherwise reach the
# job through --export=ALL.
if [ -n "${SLURM_JOB_ID:-}" ]; then export CNAME=mlperf_rl_${SLURM_JOB_ID}; else export CNAME=${CNAME:-mlperf_rl_manual}; fi
# ens3 is the 200G mlx5 front-end NIC; the 8x400G Pollara NICs (ionic_0..7, one per GPU) carry RCCL traffic.
export SOCKET_IFNAME=${SOCKET_IFNAME:-ens3}
export IB_HCA=${IB_HCA:-ionic_0,ionic_1,ionic_2,ionic_3,ionic_4,ionic_5,ionic_6,ionic_7}
export IB_GID_INDEX=${IB_GID_INDEX:-1}
# The Pollara fabric is rail-only: ionic_k reaches only the rail-k NIC of other nodes (cross-rail RDMA ends in
# IBV_WC_RETRY_EXC_ERR). Keep rings on one rail and send cross-rail peer traffic through the peer GPU (PXN).
export NCCL_CROSS_NIC=${NCCL_CROSS_NIC:-0} NCCL_PXN_DISABLE=${NCCL_PXN_DISABLE:-0} NCCL_P2P_PXN_LEVEL=${NCCL_P2P_PXN_LEVEL:-2}
# The image sets NCCL_MIN_NCHANNELS=112 (single-node xGMI tuning). Every multi-node communicator then takes at least
# 112 channels of QPs/CQs, and Megatron's process groups exhaust the ionic NICs (4096 QPs, 3968 CQs each):
# ibv_create_cq / ibv_reg_mr / ibv_modify_qp fail with EINVAL while the groups connect. Let RCCL pick (min 1).
export NCCL_MIN_NCHANNELS=${MLPERF_NCCL_MIN_NCHANNELS:-1}
# One NIC per RCCL net device (no fused virtual NICs).
export NCCL_IB_MERGE_NICS=${NCCL_IB_MERGE_NICS:-0}
# docker exec -e arguments for every NCCL_* variable of this shell (values have no spaces).
nccl_env_args() { env | grep -E '^NCCL_[A-Z0-9_]+=' | sed 's/^/-e /'; }
# The image's SGLang requantizes the Qwen3.5 GDN in_proj_qkvz / out_proj to MXFP4 after loading on gfx950. The
# requantized params have no weight_loader, so every online weight update fails (HTTP 400), and the rollout would
# not match the BF16 trainer. The MUSE FP8 paths are kept off for the same BF16 fidelity.
export SGLANG_ROCM_GDN_ONLINE_MXFP4=${SGLANG_ROCM_GDN_ONLINE_MXFP4:-0}
export SGLANG_ROCM_MUSE_DENSE_FP8=${SGLANG_ROCM_MUSE_DENSE_FP8:-0} SGLANG_ROCM_MUSE_PREFILL_DENSE_FP8=${SGLANG_ROCM_MUSE_PREFILL_DENSE_FP8:-0}
export SGLANG_ROCM_MUSE_EXTEND_FP8_Q=${SGLANG_ROCM_MUSE_EXTEND_FP8_Q:-0} SGLANG_ROCM_MUSE_VERIFY_FP8=${SGLANG_ROCM_MUSE_VERIFY_FP8:-0}
export SPUR_OPTS="-p amd-spur-v2 -A amd-primus-cicd -q ${QOS:-amd-primus-cicd-qos}"

# Burst jobs are cancelled (not requeued) on preemption. Submit a copy of this job that starts only if this one
# ends badly, and cancel it on a clean exit. Pass the script's path under ${ROOT}/scripts ($0 is Slurm's spooled
# copy). Usage in an sbatch script: guard_resubmit ${ROOT}/scripts/<name>.sbatch; ...; guard_done
# Opt-in (GUARD=1): a waiting successor counts against amd-burst-qos's 4 submitted jobs per user.
guard_resubmit() {
  [ -n "${SLURM_JOB_ID:-}" ] && [ "${GUARD:-0}" = 1 ] || return 0
  GUARD_ID=$(sbatch --parsable ${SPUR_OPTS} --dependency=afternotok:${SLURM_JOB_ID} --export=ALL "$1" 2>/dev/null || true)
  echo "=== guard successor: ${GUARD_ID:-none}"
}
# After a preemption the batch script keeps running while the job is COMPLETING; the successor must survive that.
guard_done() {
  [ -n "${GUARD_ID:-}" ] || return 0
  [ "$(squeue -h -j "${SLURM_JOB_ID}" -o %T 2>/dev/null)" = RUNNING ] && scancel "${GUARD_ID}" 2>/dev/null; true
}

# Node names do not resolve (getent) on the compute nodes, so ask each node of the job for its ${SOCKET_IFNAME}
# address. From the batch script: export NODE_IPS="$(job_node_ips)" (lines "ip host", sorted by IP); srun steps
# inherit it, and ip_of <host> reads it.
job_node_ips() {
  srun --overlap --ntasks-per-node=1 bash -c "echo \$(ip -4 -o addr show ${SOCKET_IFNAME} | awk '{split(\$4,a,\"/\"); print a[1]; exit}') \$(hostname -s)" \
    | sort -V
}
ip_of() { awk -v h="${1%%.*}" '$2 == h {print $1; exit}' <<<"${NODE_IPS:-}"; }

# Run a command once on each of the comma-separated hosts, in parallel; fails if any copy fails. Spur ignores a host
# subset in `srun -N<k> -w <hosts> --ntasks-per-node=1` (it starts one task per job node, packing two per listed
# host), so each host gets its own one-task step.
on_hosts() {
  local hosts=$1 pids=() rc=0 h p; shift
  for h in ${hosts//,/ }; do srun --overlap -N1 -n1 -w "$h" --export=ALL "$@" </dev/null & pids+=($!); done
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  return $rc
}

# ray job submit + wait, on the Ray head (inside the container): `ray job submit` alone returns, exit 0, when its log
# stream closes, which happens while the job still runs, and `ray job logs` stalled. Tail the driver's log file
# instead until the job really ends; fails unless the job SUCCEEDED.
# Usage: ray_job_run <ray job submit args> -- <entrypoint>
ray_job_run() {
  local addr=http://127.0.0.1:8265 id=miles_$(date +%s)_$$ st="" n=0 tp=""
  local f=/tmp/ray/session_latest/logs/job-driver-${id}.log
  ray job submit --address=$addr --no-wait --submission-id $id "$@" >/dev/null
  while :; do
    [ -z "$tp" ] && [ -f $f ] && { tail -n +1 -F $f & tp=$!; }
    st=$(ray job status --address=$addr $id 2>/dev/null | grep -oE "SUCCEEDED|FAILED|STOPPED" | head -1 || true)
    [ -n "$st" ] && break
    # The driver has hung for hours after the last step with its engines already shut down; a driver log that
    # stays silent for RAY_JOB_IDLE_MIN (default 20) minutes is treated as that hang.
    if [ -f $f ] && [ $(( $(date +%s) - $(stat -c %Y $f) )) -gt $(( ${RAY_JOB_IDLE_MIN:-20} * 60 )) ]; then
      echo "=== ray job $id: driver log idle ${RAY_JOB_IDLE_MIN:-20} min, stopping $(date -u)"
      ray job stop --address=$addr $id >/dev/null 2>&1; st=IDLE; break
    fi
    sleep 30; n=$(( n + 1 ))
    (( n % 10 == 0 )) && echo "=== ray job $id running $(date -u)"
  done
  if [ -n "$tp" ]; then sleep 5; kill $tp 2>/dev/null; else cat $f 2>/dev/null; fi
  echo "=== ray job $id: $st"
  [ "$st" = SUCCEEDED ]
}

# The compute nodes' /etc/uv/uv.toml and /etc/pip.conf point at a local mirror that serves a corrupt
# antlr4-python3-runtime sdist; use PyPI.
use_pypi() {
  export UV_NO_CONFIG=1 UV_DEFAULT_INDEX=https://pypi.org/simple UV_INDEX_URL=https://pypi.org/simple
  export PIP_CONFIG_FILE=/dev/null PIP_INDEX_URL=https://pypi.org/simple
}
