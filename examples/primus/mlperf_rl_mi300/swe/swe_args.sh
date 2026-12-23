# Miles flags for the MLPerf SWE task, shared by run_swe_35b.sh and run_397b.sh (DATA=swe). Source inside the
# container after env.sh; sets SWE_ARGS and exports what the agent function reads.
#   Rollouts go through the session server to the NeMo Gym swe_agents server (start_gym.sh, gym_worker.sh).
#   The reference trains on a fixed curriculum order, so prompts are not shuffled.
# env: SWE_PROMPT_DATA, NEMO_GYM_URL, SESSION_WORKERS,
#      SWE_EVAL_DATA (enables the validation eval: EVAL_N samples per task at T=0.1, top_p=0.95, pass@k logged as
#      eval/swe_val-pass@k), EVAL_N (4), EVAL_INTERVAL, EVAL_FROM_STEP (also every step from this one on),
#      SKIP_EVAL_BEFORE_TRAIN=1
SWE_DIR=${MILES_DIR}/examples/primus/mlperf_rl_mi300/swe
export PYTHONPATH=${SWE_DIR}:${PYTHONPATH}
export NEMO_GYM_URL=${NEMO_GYM_URL:-http://127.0.0.1:12000}
# Gym queues /run calls beyond its concurrency, and a 1004-episode eval waits there; the agent itself stops at 1800 s.
export NEMO_GYM_RUN_TIMEOUT=${NEMO_GYM_RUN_TIMEOUT:-21600}
SWE_PROMPT_DATA=${SWE_PROMPT_DATA:-${ROOT}/data/swe/r2e_easy_train_miles.jsonl}
SWE_ARGS=(
  --prompt-data "${SWE_PROMPT_DATA}" --input-key prompt --metadata-key metadata
  --apply-chat-template-kwargs '{"enable_thinking": false}'
  --custom-generate-function-path miles.rollout.generate_hub.agentic_tool_call.generate
  --custom-agent-function-path swe_agent_function.run
  # The agent is one async /run call. subproc would fork the rollout process, which holds the batch's R3 arrays
  # (100+ GB), for every episode: seconds per fork with its event loop blocked, so /samples replies stall past
  # MILES_SESSION_REQUEST_TIMEOUT and their groups are aborted.
  --custom-agent-function-mode inline
  --custom-rm-path swe_agent_function.reward_func
  --dynamic-sampling-filter-path miles.rollout.filter_hub.dynamic_sampling_filters.check_no_aborted
  --use-session-server --session-server-ip 0.0.0.0 --session-server-port "${SESSION_PORT:-30100}"
  --session-server-workers "${SESSION_WORKERS:-16}" --tito-model qwen35
  --sglang-tool-call-parser qwen3_coder --sglang-reasoning-parser qwen3
  --rollout-temperature 1.0 --rollout-top-p 1.0
)
if [ -n "${SWE_EVAL_DATA:-}" ]; then
  SWE_ARGS+=(--eval-prompt-data swe_val "${SWE_EVAL_DATA}" --n-samples-per-eval-prompt "${EVAL_N:-4}"
    --eval-temperature 0.1 --eval-top-p 0.95 --eval-interval "${EVAL_INTERVAL:-1}" --log-passrate)
  if [ -n "${EVAL_FROM_STEP:-}" ]; then SWE_ARGS+=(--eval-from-step "${EVAL_FROM_STEP}"); fi
  if [ "${SKIP_EVAL_BEFORE_TRAIN:-0}" = 1 ]; then SWE_ARGS+=(--skip-eval-before-train); fi
fi
