#!/bin/bash
#SBATCH --job-name=qwen4-train-ab
#SBATCH --partition=amd-spur-v2
#SBATCH --account=amd-primus-cicd
#SBATCH --qos=amd-primus-cicd-qos
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
#SBATCH --time=03:00:00
#SBATCH --output=/shared_nfs/yuankach/runs/qwen4-rl/logs/train-ab-%j.out
# Qwen4-35B-A3B trainer-side A/B: every arm trains (train-only, no rollout engines) on the same recorded rollouts,
# REPLAY/{0,1}.pt from smoke A job 418334's r3 phase, replayed as steps 0, 1, 0, 1 (R3 on, routing checked).
# Each node runs its own one-node Ray cluster, so two arms run at once; a round ends when both finish.
#   round 1  A: base_cold   CPU Adam, full recompute, empty triton cache C on /shared_nfs
#            B: gpuadam     GPU Adam, full recompute, its own empty cache D
#   round 2  A: selective   CPU Adam, selective recompute, cache C (warm)
#            B: base_warm   base_cold again on a node that never used C: the persistent-cache cold start
#   round 3  A: sel_gpuadam GPU Adam, selective recompute, cache C
#            B: none_gpuadam GPU Adam, no recompute, cache C
# After round 1, files the container wrote outside the caches and the checkout are listed (other JIT output).
# Compare: perf/{log_probs,actor_train,optimizer_step}_time per step, peak memory, and train/* and routing/*
# metrics, which must match base_cold up to kernel nondeterminism (and Adam rounding for the GPU Adam arms).
set -uo pipefail
R=/shared_nfs/yuankach/runs/qwen4-rl
M=${MILES_DIR:-${R}/miles}
Q=${M}/examples/primus/qwen4
PRIMUS_DIR=${PRIMUS_DIR:-${R}/Primus}
LOCAL=${LOCAL:-/mnt/m2m_nobackup/yuankach/qwen4}
CNAME=qwen4_rl
OUT=${R}/train-ab/${SLURM_JOB_ID}
CACHE=${R}/cache/train-ab-${SLURM_JOB_ID}
REPLAY=${REPLAY:-${R}/replay/418334-r3}
TURBO_WHEEL=/shared_nfs/yuankach/Primus_Miles/wheels/primus_turbo-0.5.1.dev20-cp312-cp312-linux_x86_64.whl
TURBO_PYTHONPATH=/shared_nfs/yuankach/Primus_Miles/pydeps/flydsl-0.2.4
mkdir -p "${OUT}" "${CACHE}/C" "${CACHE}/D"
ts() { date -u +%FT%TZ; }
st() { echo "$1 $2 $(ts)" >> "${OUT}/status.txt"; echo "== $(ts) $1 rc=$2"; }

mapfile -t NODES < <(scontrol show hostnames "${SLURM_JOB_NODELIST}")
ALL=$(IFS=,; echo "${NODES[*]}")
ip_of() { srun --overlap -N1 -n1 -w "$1" bash -c "ip -4 -o addr show ens3 | awk '{print \$4}' | cut -d/ -f1"; }
A=${NODES[0]}; A_IP=$(ip_of "${A}"); B=${NODES[1]}; B_IP=$(ip_of "${B}")
echo "job ${SLURM_JOB_ID} qos ${SLURM_JOB_QOS:-?} node A ${A} (${A_IP}) node B ${B} (${B_IP})"
echo "miles $(git -C "${M}" rev-parse --short HEAD) primus $(git -C "${PRIMUS_DIR}" rev-parse --short HEAD)" | tee "${OUT}/versions.txt"

cleanup() {
  srun --overlap -N2 -n2 --ntasks-per-node=1 -w "${ALL}" bash -c "docker exec ${CNAME} bash -c 'ray stop --force' >/dev/null 2>&1; docker rm -f ${CNAME} >/dev/null 2>&1; true"
}
trap cleanup EXIT

srun -N2 -n2 --ntasks-per-node=1 -w "${ALL}" --kill-on-bad-exit=1 env CNAME=${CNAME} LOCAL=${LOCAL} bash "${Q}/crusoe_node.sh" \
  > "${OUT}/node_prep.log" 2>&1; st node_prep $?
grep -q "^node_prep 0" "${OUT}/status.txt" || { tail -30 "${OUT}/node_prep.log"; exit 1; }
HF_CKPT=${LOCAL}/Qwen4-35B-A3B
srun --overlap -N2 -n2 --ntasks-per-node=1 -w "${ALL}" docker exec ${CNAME} pip install --no-deps -q "${TURBO_WHEEL}" >/dev/null 2>&1
srun --overlap -N2 -n2 --ntasks-per-node=1 -w "${ALL}" docker exec ${CNAME} touch /tmp/qwen4_train_ab_marker

# run_arm NODE NODE_IP ARM: start a one-node Ray cluster on NODE and train ARM on the replayed rollouts.
run_arm() {
  local node=$1 ip=$2 arm=$3 envs cache=C
  case "${arm}" in
    base_cold|base_warm) envs="RECOMPUTE=full GPU_ADAM=0" ;;
    gpuadam)      envs="RECOMPUTE=full GPU_ADAM=1"; cache=D ;;
    selective)    envs="RECOMPUTE=selective GPU_ADAM=0" ;;
    sel_gpuadam)  envs="RECOMPUTE=selective GPU_ADAM=1" ;;
    none_gpuadam) envs="RECOMPUTE=none GPU_ADAM=1" ;;
    *) st "${arm}-unknown" 1; return ;;
  esac
  echo "== $(ts) ${node} arm ${arm}: ${envs} cache ${cache}"
  echo "${arm} start $(ts)" >> "${OUT}/status.txt"
  srun --overlap -N1 -n1 -w "${node}" docker exec ${CNAME} bash -c "
    ray stop --force >/dev/null 2>&1
    ray start --head --node-ip-address ${ip} --num-gpus 8 --disable-usage-stats --dashboard-host=127.0.0.1 --dashboard-port=8265 >/dev/null
    export ${envs} CP=4 MAX_TOKENS_PER_GPU=8192 NUM_ROLLOUT=4 CHECK_ROUTING=1 DUMP_DETAILS=0
    export OUT=${OUT}/${arm} HF_CKPT=${HF_CKPT} MILES_DIR=${M} PRIMUS_DIR=${PRIMUS_DIR} MASTER_ADDR=${ip}
    export TRITON_CACHE_DIR=${CACHE}/${cache} TURBO_PYTHONPATH=${TURBO_PYTHONPATH}
    bash ${Q}/run-qwen4-35B-A3B-bf16-rl.sh --load-debug-rollout-data '${REPLAY}/{rollout_id}.pt'
    rc=\$?; ray stop --force >/dev/null 2>&1; exit \$rc" > "${OUT}/${arm}.log" 2>&1
  local rc=$?; grep -q "Job 'raysubmit_[A-Za-z0-9]*' succeeded" "${OUT}/${arm}.log" || [ $rc -ne 0 ] || rc=1
  st "${arm}" "${rc}"
}

round() { run_arm "${A}" "${A_IP}" "$1" & run_arm "${B}" "${B_IP}" "$2" & wait; }

round base_cold gpuadam
srun --overlap -N1 -n1 -w "${A}" docker exec ${CNAME} bash -c \
  "find / -xdev \\( -path /proc -o -path /sys -o -path /shared_nfs -o -path /mnt -o -path /tmp/ray \\) -prune -o -type f -newer /tmp/qwen4_train_ab_marker -printf '%s %h\n' 2>/dev/null \
   | awk '{s[\$2]+=\$1; n[\$2]++} END {for (d in s) printf \"%10.1f MB %6d files %s\n\", s[d]/1e6, n[d], d}' | sort -rn | head -40" \
  > "${OUT}/new_files_after_cold.txt" 2>&1
du -sh "${CACHE}/C" "${CACHE}/D" >> "${OUT}/new_files_after_cold.txt" 2>&1
round selective base_warm
round sel_gpuadam none_gpuadam
echo "== $(ts) done"; cat "${OUT}/status.txt"
