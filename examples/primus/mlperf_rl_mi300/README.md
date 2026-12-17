# MLPerf Training LLM RL (Qwen3.5-397B-A17B) on MI300X with the Primus backend

Launch scripts from the 8 trainer + 8 SGLang node bring-up on the useocpslog-002 Slurm cluster. Paths in `env.sh`
point at that cluster's shared filesystem (`ROOT=/shared_inference/yuankach/mlperf-rl`, which holds this directory
under `scripts/`); change them before using the scripts elsewhere.

Configuration: PP8 x EP8 x CP8 (zigzag) trainer with dynamic batching, CPU-offloaded distributed Adam, 8 SGLang TP8
engines, fully async, R3 routing replay, BF16, recipe `examples/primus/qwen3.5-397B-A17B-bf16-rl.yaml`.

## Entry points

- `run16.sbatch`: self-driving 16-node job (`--requeue`): containers, per-PP-stage checkpoint slice staging,
  torch_dist conversion, Ray cluster, then `run_397b.sh` for each entry of `VARIANTS` (`tag:ENV=V,ENV=V;...`).
  `SGLANG_LOCAL_WEIGHTS=1` stages the HF checkpoint to the rollout nodes' NVMe and loads real weights there.
- `run_397b.sh`: the training command, run inside the head container. `PROFILE=1` adds the torch profiler on
  `PROFILE_RANKS` for rollout steps `PROFILE_STEP_START..PROFILE_STEP_END`, plus `TORCH_LOGS=recompiles` and Triton
  autotune logging.
- `run_smoke_35b.sh`: single-node Qwen3.5-35B-A3B feature smoke (CP, dynamic batching, async, R3).
- `start_container.sh`: starts the image on every node and applies `patches/`.

## Infera router

`ROUTER=infera` (`run_397b.sh`, `run16.sbatch` `VARIANTS=infera:ROUTER=infera`) or `--router infera` puts AMD Infera's
routing policy, circuit breaker and session affinity in front of the SGLang engines in place of sgl-router (see
`miles/router/infera/`). Infera is pure Python: put a checkout of https://github.com/AMD-AGI/Infera (`INFERA_DIR`,
default `${ROOT}/work/Infera`) and a `pip install --target` of its missing dependencies (`INFERA_DEPS`, default
`${ROOT}/work/infera-deps`; only `nats-py` is missing from the image) on `PYTHONPATH`; `run_397b.sh` does this for
`ROUTER=infera`. No etcd is needed. Weight updates still go from the trainer to the engines directly.

## Patches applied at container start

- `patches/fla_cp_lds.py`: adds `BV=16` and `num_stages=1` to fla's CP GDN merge kernel autotune configs so one fits
  MI300's 64 KB LDS.
- `patches/fla_autotune_nb.py`: with `FLA_AUTOTUNE_IGNORE_NB=1` (the `run_397b.sh` default), drops `NB` from the
  `causal_conv1d` and `layer_norm_gated` autotune keys. Without it, every new microbatch size re-autotunes those
  kernels in each process and stalls the pipeline (train steps of 400-850 s instead of 30-55 s). fla v0.6.0+
  already dropped `NB` from the `causal_conv1d` key (fla-org/flash-linear-attention#1154); the patch is for the
  older fla in the image.
- `primus_models/qwen3_5_397B_A17B.yaml`: Primus model preset the recipe extends; copy it into
  `${PRIMUS_DIR}/primus/configs/models/megatron/` if your Primus checkout lacks it.

## SWE harness (`swe/`)

Reference SWE-agent rollouts (NeMo Gym `swe_agents` with nv-OpenHands CodeActAgent on R2E-Gym Apptainer SIFs,
NeMo-RL `grpo_qwen35_397b_swe_openhands_async.yaml` settings) driven by Miles' agentic rollout and session server.

- `gym_swe_agents_policy_base_url.patch`: applies to NeMo Gym 610a08ab (the reference submodule pin). Adds an
  optional `policy_base_url` to the `swe_agents` `/run` request; when set, OpenHands sends its model calls to that
  URL (a Miles session path such as `http://host:port/sessions/<id>/v1`) through a `sitecustomize` overlay bound
  into the agent sandbox.
- `start_gym.sh`: starts Gym (own Ray head on non-default ports) on the node's host, where Apptainer runs.
- `swe_agent_function.py`: Miles `--custom-agent-function-path` / `--custom-rm-path` that posts each sample to Gym's
  `/run` with its session URL and returns the Gym reward.
- `prepare_r2e_data.py`: converts the Gym R2E-Gym JSONL to Miles prompt data.
- `sglang_server.sh` + `run_instances.py`: standalone SGLang and a direct Gym `/run` client for harness checks.
- `run_swe_35b.sh`: single-node Qwen3.5-35B-A3B Miles SWE smoke (4 trainer + 4 rollout GPUs, fully async).
  `EVAL_ONLY=1` with `SWE_EVAL_DATA` runs only the validation eval.
- `swe_args.sh`: the Miles SWE flags shared with `run_397b.sh DATA=swe`. `SWE_EVAL_DATA` adds the MLPerf validation
  eval (4 samples per task, T=0.1, top_p=0.95, `--log-passrate`), which logs `eval/swe_val-pass@4`.
- `gym_worker.sh`, `launch_gym.sh`: multi-node Gym. Workers join the Gym Ray head, and episodes (0.1-CPU Ray tasks,
  SPREAD) run on every Gym host, with per-host Ray CPUs sized for `GYM_CONCURRENCY` (default 256).
- `swe35.sbatch`: self-driving 4-node 35B SWE job (Miles + Gym head on node 0, Gym workers on the rest).
  `run16.sbatch` with `DATA=swe` runs the 397B SWE task with Gym on the 8 rollout nodes.

The first Gym start builds the OpenHands and SWE-bench setup trees under the Gym checkout (about 40 minutes on
NFS). If Poetry's nemo-gym git checkout in `swe_openhands_setup/OpenHands/.venv/src/Gym` comes up without a working
tree ("does not appear to be a Python project"), run `git reset --hard HEAD` there; the build retry then succeeds.

## Tools

`tools/` holds the NFS and SGLang weight-load tests and the autotune samplers and trace summaries used to diagnose
the step-time stalls.
