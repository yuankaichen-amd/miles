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

## Tools

`tools/` holds the NFS and SGLang weight-load tests and the autotune samplers and trace summaries used to diagnose
the step-time stalls.
