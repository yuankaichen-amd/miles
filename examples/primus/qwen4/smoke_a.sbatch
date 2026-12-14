#!/bin/bash
#SBATCH --job-name=qwen4-smoke-a
#SBATCH --partition=amd-spur-v2
#SBATCH --account=amd-primus-cicd
#SBATCH --qos=amd-primus-cicd-qos
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
#SBATCH --time=04:00:00
#SBATCH --output=/shared_nfs/yuankach/runs/qwen4-rl/logs/smoke-a-%j.out
# Qwen4-35B-A3B smoke A on 1 training + 1 inference Crusoe node: DAPO-Math, dapo reward, synchronous train.py.
#   phase cp1     CP1, MAX_TOKENS_PER_GPU 16384, 8K responses, 5 steps, CPU Adam and full recompute (memory)
#   phase cp4     CP4 --allgather-cp, MAX_TOKENS_PER_GPU 8192, 32K episode cap, 5 steps, sync save at the end
#                 (model only; the Adam state would be ~0.4 TB)
#   phase resume  CP4 from that save, 2 more steps
#   phase resume_r3  resume with rollout routing replay (R3), for the train-vs-rollout log-prob diff against resume
#   phase check   CP4 from the HF weights, 2 steps, logging the per-layer routing disagreement with the rollout
#   phase r3      check with R3, 2 steps, sync save at the end: same weights and prompts as check, so a matched A/B
#   phase reload  r3 from that save, 1 more step (skipped when the save did not complete); reload_gon with decode
#                 CUDA graphs on (RESUME_CKPT can point it at an earlier job's save)
#   The resume, check, r3 and reload phases log the routing disagreement (--check-rollout-routing).
#   cp1, cp4, resume and check route on the trainer's own top-k. Launcher defaults: R3, bf16 router, decode CUDA
#   graphs, eight TP1 engines (goff / gon pin TP2).
#   phase goff / gon / gon_tp1  1 R3 step from the HF weights with SGLang decode CUDA graphs off / on / on with
#                 TP1 engines (same prompts); gon* are skipped when GRAPH_CHECK=1 found a capture failure
#   phase long    LONG_STEPS (150) steps of 32 prompts x 8 samples: 48-prompt over-sampling, DAPO filter dropping
#                 groups whose rewards are all equal, partial rollout only with PARTIAL_ROLLOUT=1 (groups still
#                 generating when the batch fills are otherwise dropped); model-only save every 5 steps to RESUME_CKPT
#                 (the newest 2 kept, plus every 50th), resumed from there when a save exists (Adam state restarts)
#   Saves go to /shared_nfs so any node can load them. A failed phase does not stop the later ones.
# Pass: steps finish; train_rollout_logprob_abs_diff stays at its step-0 level after every sync and is similar at
# CP1 and CP4; sync time and peak memory logged; the resume loads and trains. CP1 vs CP4 numerics with backward and
# the dynamic-batching comparison are bc-d112bd82's run_qwen4_cp.py gate (job 407308), not repeated here.
# The QoS header is the default; sbatch --account/--qos overrides it.
set -uo pipefail
R=/shared_nfs/yuankach/runs/qwen4-rl
M=${MILES_DIR:-${R}/miles}
Q=${M}/examples/primus/qwen4
PRIMUS_DIR=${PRIMUS_DIR:-${R}/Primus}
LOCAL=${LOCAL:-/mnt/m2m_nobackup/yuankach/qwen4}
CNAME=qwen4_rl
OUT=${R}/smoke-a/${SLURM_JOB_ID}
PHASES=${PHASES:-cp1 cp4 resume}
TURBO_WHEEL=/shared_nfs/yuankach/Primus_Miles/wheels/primus_turbo-0.5.1.dev20-cp312-cp312-linux_x86_64.whl
TURBO_PYTHONPATH=/shared_nfs/yuankach/Primus_Miles/pydeps/flydsl-0.2.4
mkdir -p "${OUT}"
ts() { date -u +%FT%TZ; }
st() { echo "$1 $2 $(ts)" >> "${OUT}/status.txt"; echo "== $(ts) $1 rc=$2"; }

mapfile -t NODES < <(scontrol show hostnames "${SLURM_JOB_NODELIST}")
ALL=$(IFS=,; echo "${NODES[*]}")
ip_of() { srun --overlap -N1 -n1 -w "$1" bash -c "ip -4 -o addr show ens3 | awk '{print \$4}' | cut -d/ -f1"; }
HEAD=${NODES[0]}; HEAD_IP=$(ip_of "${HEAD}"); WORKER=${NODES[1]}
# Ray sorts its all-GPU placement group by node IP, so the trainer lands on the lower-IP node.
TRAINER=$(for n in "${NODES[@]}"; do echo "$(ip_of "$n") $n"; done | sort -t. -k1,1n -k2,2n -k3,3n -k4,4n | head -1 | awk '{print $2}')
echo "job ${SLURM_JOB_ID} qos ${SLURM_JOB_QOS:-?} nodes ${ALL}; ray head ${HEAD} (${HEAD_IP}); trainer ${TRAINER}"
echo "miles $(git -C "${M}" rev-parse --short HEAD) primus $(git -C "${PRIMUS_DIR}" rev-parse --short HEAD)" | tee "${OUT}/versions.txt"

cleanup() {
  srun --overlap -N2 -n2 --ntasks-per-node=1 -w "${ALL}" bash -c "docker exec ${CNAME} bash -c 'ray stop --force; pkill -9 -f [s]glang' >/dev/null 2>&1; docker rm -f ${CNAME} >/dev/null 2>&1; true"
}
trap cleanup EXIT

srun -N2 -n2 --ntasks-per-node=1 -w "${ALL}" --kill-on-bad-exit=1 env CNAME=${CNAME} LOCAL=${LOCAL} bash "${Q}/crusoe_node.sh" \
  > "${OUT}/node_prep.log" 2>&1; st node_prep $?
grep -q "^node_prep 0" "${OUT}/status.txt" || { tail -30 "${OUT}/node_prep.log"; exit 1; }
HF_CKPT=${LOCAL}/Qwen4-35B-A3B
srun --overlap -N2 -n2 --ntasks-per-node=1 -w "${ALL}" docker exec ${CNAME} pip install --no-deps -q "${TURBO_WHEEL}" >/dev/null 2>&1
srun --overlap -N2 -n2 --ntasks-per-node=1 -w "${ALL}" docker exec ${CNAME} python3 -c \
  "from sglang.srt.function_call.function_call_parser import FunctionCallParser as F; assert 'qwen4' in F.ToolCallParserEnum; print('overlay ok')" \
  >> "${OUT}/node_prep.log" 2>&1
# The replay unit tests (CPU, about a minute) for the checkout under test; a failure is logged, not fatal.
srun --overlap -N1 -n1 -w "${HEAD}" docker exec -w "${M}" ${CNAME} bash -c \
  "PYTHONPATH=${M}:/root/Megatron-LM python3 -m pytest -q -p no:cacheprovider tests/fast/utils/test_replay_base.py" \
  > "${OUT}/unit_replay.log" 2>&1; st unit_replay $?
# Primus' rollout-numerics (RoPE, GDN dt_bias) and heterogeneous-checkpoint tests for the checkout under test.
srun --overlap -N1 -n1 -w "${HEAD}" docker exec -w "${PRIMUS_DIR}" ${CNAME} bash -c \
  "PYTHONPATH=${PRIMUS_DIR}:/root/Megatron-LM python3 -m pytest -q -p no:cacheprovider tests/unit_tests/backends/megatron/qwen4_moe/test_qwen4_rollout_numerics.py 'tests/unit_tests/backends/megatron/qwen4_moe/test_qwen4_context_parallel.py::test_dist_checkpoint_keys_heterogeneous_layers_individually'" \
  > "${OUT}/unit_primus.log" 2>&1; st unit_primus $?
# GRAPH_CHECK=1: greedy decode of the same prompts on four engines at once on the worker node (eager TP2, graph
# TP2, graph TP2 returning routed experts, graph TP1), so a GDN / QSA / hyper-connection capture failure or a
# divergence from eager shows before any RL phase uses graphs.
if [ "${GRAPH_CHECK:-0}" = 1 ]; then
  GC=${OUT}/graph_check
  srun --overlap -N1 -n1 -w "${WORKER}" docker exec ${CNAME} bash -c "
    export HF_CKPT=${HF_CKPT} SGLANG_USE_AITER=1 HSA_NO_SCRATCH_RECLAIM=1 PYTHONPATH=/sgl-workspace/sglang/python
    G='timeout 1800 python3 ${Q}/graph_check.py --out ${GC}'
    \$G --name eager_tp2 --tp 2 --base-gpu 0 --port 31000 > ${GC}.eager_tp2.log 2>&1 &
    \$G --name graph_tp2 --tp 2 --base-gpu 2 --port 32000 --graph > ${GC}.graph_tp2.log 2>&1 &
    \$G --name graph_tp2_r3 --tp 2 --base-gpu 4 --port 33000 --graph --routed-experts > ${GC}.graph_tp2_r3.log 2>&1 &
    \$G --name graph_tp1 --tp 1 --base-gpu 6 --port 34000 --graph > ${GC}.graph_tp1.log 2>&1 &
    wait; pkill -9 -f '[s]glang.launch_server|[s]glang::'; python3 ${Q}/graph_check.py --compare ${GC}" > "${GC}.txt" 2>&1
  st graph_check $?
fi
graph_ok() { [ "${GRAPH_CHECK:-0}" != 1 ] || { [ -s "$1" ] && ! grep -q '"error"' "$1"; }; }

ray_up() {
  srun --overlap -N1 -n1 -w "${HEAD}" docker exec ${CNAME} bash -c \
    "ray stop --force >/dev/null 2>&1; pkill -9 -f [s]glang; ray start --head --node-ip-address ${HEAD_IP} --num-gpus 8 --disable-usage-stats --dashboard-host=127.0.0.1 --dashboard-port=8265" >/dev/null
  srun --overlap -N1 -n1 -w "${WORKER}" docker exec ${CNAME} bash -c \
    "ray stop --force >/dev/null 2>&1; pkill -9 -f [s]glang; ray start --address ${HEAD_IP}:6379 --num-gpus 8 --disable-usage-stats" >/dev/null
  for _ in $(seq 1 60); do
    g=$(srun --overlap -N1 -n1 -w "${HEAD}" docker exec ${CNAME} python3 -c "import ray; ray.init(address='auto', logging_level='ERROR'); print(int(ray.cluster_resources().get('GPU', 0)))" 2>/dev/null)
    [ "${g:-0}" -ge 16 ] && return 0; sleep 5
  done
  return 1
}

# RESUME_CKPT points a resume-only run (PHASES=resume) at an earlier job's save copied to /shared_nfs.
CKPT=${RESUME_CKPT:-${R}/ckpt/ckpt-smoke-a-${SLURM_JOB_ID}}
for phase in ${PHASES}; do
  case "${phase}" in
    cp1)    ENVS="CP=1 MAX_TOKENS_PER_GPU=16384 RESPONSE_LEN=8192 NUM_ROLLOUT=5 ROUTING_REPLAY=0 RECOMPUTE=full GPU_ADAM=0"; EXTRA="" ;;
    cp4)    ENVS="CP=4 MAX_TOKENS_PER_GPU=8192 NUM_ROLLOUT=5 ROUTING_REPLAY=0"; EXTRA="--save ${CKPT} --save-interval 5 --no-save-optim" ;;
    resume) ENVS="CP=4 MAX_TOKENS_PER_GPU=8192 NUM_ROLLOUT=7 ROUTING_REPLAY=0 CHECK_ROUTING=1"; EXTRA="--load ${CKPT} --no-load-optim --no-load-rng" ;;
    resume_r3) ENVS="CP=4 MAX_TOKENS_PER_GPU=8192 NUM_ROLLOUT=7 ROUTING_REPLAY=1 CHECK_ROUTING=1"; EXTRA="--load ${CKPT} --no-load-optim --no-load-rng" ;;
    check)  ENVS="CP=4 MAX_TOKENS_PER_GPU=8192 NUM_ROLLOUT=2 ROUTING_REPLAY=0 CHECK_ROUTING=1"; EXTRA="" ;;
    r3)     ENVS="CP=4 MAX_TOKENS_PER_GPU=8192 NUM_ROLLOUT=2 ROUTING_REPLAY=1 CHECK_ROUTING=1"; EXTRA="--save ${CKPT} --save-interval 2 --no-save-optim" ;;
    reload) ENVS="CP=4 MAX_TOKENS_PER_GPU=8192 NUM_ROLLOUT=3 ROUTING_REPLAY=1 CHECK_ROUTING=1"; EXTRA="--load ${CKPT} --no-load-optim --no-load-rng" ;;
    reload_gon) ENVS="CP=4 MAX_TOKENS_PER_GPU=8192 NUM_ROLLOUT=3 ROUTING_REPLAY=1 CHECK_ROUTING=1 DECODE_GRAPH=1"; EXTRA="--load ${CKPT} --no-load-optim --no-load-rng" ;;
    goff)   ENVS="CP=4 MAX_TOKENS_PER_GPU=8192 NUM_ROLLOUT=1 CHECK_ROUTING=1 DECODE_GRAPH=0 ROLLOUT_TP=2"; EXTRA="" ;;
    gon)    ENVS="CP=4 MAX_TOKENS_PER_GPU=8192 NUM_ROLLOUT=1 CHECK_ROUTING=1 DECODE_GRAPH=1 ROLLOUT_TP=2"; EXTRA=""
            graph_ok "${OUT}/graph_check/graph_tp2_r3.json" || { st "${phase}-graph-check-failed" 1; continue; } ;;
    gon_tp1) ENVS="CP=4 MAX_TOKENS_PER_GPU=8192 NUM_ROLLOUT=1 CHECK_ROUTING=1 DECODE_GRAPH=1 ROLLOUT_TP=1"; EXTRA=""
            graph_ok "${OUT}/graph_check/graph_tp1.json" || { st "${phase}-graph-check-failed" 1; continue; } ;;
    long)   ENVS="CP=4 MAX_TOKENS_PER_GPU=8192 NUM_ROLLOUT=${LONG_STEPS:-150} ROLLOUT_BATCH_SIZE=32 N_SAMPLES=8 CHECK_ROUTING=1 DUMP_DETAILS=0"
            EXTRA="--save ${CKPT} --save-interval 5 --no-save-optim --keep-recent-checkpoints 2 --keep-checkpoint-every 50"
            EXTRA+=" --over-sampling-batch-size 48"
            # Continuing a partial sample prefills a prompt longer than QSA's 2048 top-k, and SGLang's QSA prefill
            # gather (_compact_kv) faults on it (job 421045).
            [ "${PARTIAL_ROLLOUT:-0}" = 1 ] && EXTRA+=" --partial-rollout"
            EXTRA+=" --dynamic-sampling-filter-path miles.rollout.filter_hub.dynamic_sampling_filters.check_reward_nonzero_std"
            [ -s "${CKPT}/latest_checkpointed_iteration.txt" ] && EXTRA+=" --load ${CKPT} --no-load-optim --no-load-rng" ;;
    *)      st "${phase}-unknown" 1; continue ;;
  esac
  if [[ "${EXTRA}" == *--load* ]] && [ ! -s "${CKPT}/latest_checkpointed_iteration.txt" ]; then
    st "${phase}-no-checkpoint" 1; continue
  fi
  ray_up || { st "${phase}-ray" 1; break; }
  echo "== $(ts) phase ${phase}: ${ENVS} ${EXTRA}"
  srun --overlap -N1 -n1 -w "${HEAD}" docker exec ${CNAME} bash -c "
    export ${ENVS} OUT=${OUT}/${phase} HF_CKPT=${HF_CKPT} MILES_DIR=${M} PRIMUS_DIR=${PRIMUS_DIR} MASTER_ADDR=${HEAD_IP}
    export JIT_CACHE=${R}/cache/jit TURBO_PYTHONPATH=${TURBO_PYTHONPATH}
    bash ${Q}/run-qwen4-35B-A3B-bf16-rl.sh ${EXTRA}" > "${OUT}/${phase}.log" 2>&1
  rc=$?; grep -q "Job 'raysubmit_[A-Za-z0-9]*' succeeded" "${OUT}/${phase}.log" || [ $rc -ne 0 ] || rc=1
  st "${phase}" "${rc}"
done
echo "== $(ts) done"; cat "${OUT}/status.txt"
