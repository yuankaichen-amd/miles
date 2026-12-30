# Shared settings for the MLPerf RL (Qwen3.5-397B) bring-up on the MI300X cluster.
export IMAGE=${IMAGE:-rocm/sgl-dev:miles-rocm10-mi30x-20261208}
export ROOT=/shared_inference/yuankach/mlperf-rl
export WORK=${ROOT}/work
export MILES_DIR=${MILES_DIR:-${WORK}/miles}
export PRIMUS_DIR=${WORK}/Primus
export MEGATRON_DIR=/root/Megatron-LM
export SGLANG_DIR=/sgl-workspace/sglang/python
export MODELS=/shared_inference/models
export LOCAL_ROOT=/mnt/m2m_nobackup/yuankach-mlperf
export TURBO_WHEEL=${TURBO_WHEEL:-/shared_inference/yuankach/glm53/wheels/primus_turbo-0.5.1.dev20-cp312-cp312-linux_x86_64.whl}
export TURBO_PYTHONPATH=${TURBO_PYTHONPATH:-/shared_inference/yuankach/glm53/pydeps/flydsl-0.2.4}
export CNAME=${CNAME:-mlperf_rl_${SLURM_JOB_ID:-manual}}
export SOCKET_IFNAME=${SOCKET_IFNAME:-eth0}
