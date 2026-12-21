#!/bin/bash
# Standalone SGLang OpenAI server for harness tests without the trainer (run inside the container).
# env: MODEL (HF dir), TP, GPUS (HIP_VISIBLE_DEVICES), PORT, CTX
set -euo pipefail
export SGLANG_USE_AITER=1 HIP_FORCE_DEV_KERNARG=1 SGLANG_DISABLE_MULTIMEM_AG=1
export HIP_VISIBLE_DEVICES=${GPUS:-0,1,2,3}
exec python3 -m sglang.launch_server --model-path ${MODEL:-/mnt/m2m_nobackup/yuankach-mlperf/models/Qwen3.5-35B-A3B} \
  --served-model-name policy --tp ${TP:-4} --host 0.0.0.0 --port ${PORT:-30000} \
  --context-length ${CTX:-65536} --mem-fraction-static 0.8 \
  --tool-call-parser qwen3_coder --reasoning-parser qwen3
