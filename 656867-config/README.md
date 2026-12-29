---
cursor:
  subagentId: "bc-3debedc7-49f1-507b-8235-8d6067cd5653"
---

# Job 656867: configuration of the successful 32-node 397B run

Qwen3.5-397B-A17B GRPO on the SWE task, 32 MI300X nodes. There were 8 trainer nodes and 24 rollout nodes, with one 8-GPU SGLang engine per rollout node and one Infera router. The run started from the base model, with no checkpoint in its `ckpt` directory. It reached the target at step 10, with eval pass@4 = 0.7570 at 00:10:46 UTC on Dec 29, 2026 (4:10 PM PST on Dec 28). The run started at 20:40:27 UTC on Dec 28 and the training process exited 0 at 00:12:10 UTC on Dec 29 (12:40 PM to 4:12 PM PST on Dec 28).

## Code

| Repo | Commit | Branch | Checkout used |
|---|---|---|---|
| Miles | `8e51ab0d1d` "Send SGLang weight-update calls over fresh connections" | `cursor/qwen35-397b-mlperf-5653` on fork `yuankaichen-amd/miles` (tip, clean tree) | `work/miles` |
| Infera | `5ec8029fc` "Give the mixed router one connection pool per worker" | `cursor/infera-router-passthrough-5653` on fork `yuankaichen-amd/Infera` (tip). It is upstream AMD-AGI/Infera `8c2b9eaec` (main, #273) plus `670c57da7` (forward mixed-router bodies as bytes + orjson) and `5ec8029fc`. | `work/Infera`, detached at `5ec8029fc` |
| Primus | `ee96b2d65` (AMD-AGI/Primus main, #1366) plus one untracked file, `primus/configs/models/megatron/qwen3_5_397B_A17B.yaml` (copied here) | `main` | `work/Primus` |
| SGLang, Megatron | from the image | n/a | `/sgl-workspace/sglang/python`, `/root/Megatron-LM` |

- **Image:** `rocm/sgl-dev:miles-rocm10-mi30x-20261208`. Its SGLang is 1.0.1.dev96+g3e3f51438.
- **Other dependencies:** the Primus Turbo wheel `/shared_inference/yuankach/glm53/wheels/primus_turbo-0.5.1.dev20-cp312-cp312-linux_x86_64.whl` and `flydsl-0.2.4` from `/shared_inference/yuankach/glm53/pydeps`. See `scripts/env.sh`.
- **Model and data:** HF checkpoint `/shared_inference/models/Qwen/Qwen3.5-397B-A17B` and reference `/shared_inference/yuankach/mlperf-rl/models/Qwen3.5-397B-A17B_torch_dist`. Data is `data/swe/r2e_easy_train_miles.jsonl` and `r2e_easy_val_miles.jsonl`.
- **OpenHands sessions folder:** emptied before launch. A folder with about 159k stale sessions slowed every episode start.

## Launch

The exact submit line isn't recorded, because Slurm accounting can't be reached from this host. The command below is reconstructed from `logs/ttt-656867.out`, the args dump, and the state files in the run directory. Each value is accounted for in the list after it.

```bash
cd /shared_inference/yuankach/mlperf-rl
TTT_DIR=$PWD/ttt/infera-gbs512-32n-passthrough NUM_ROLLOUT=10 MAX_CHAIN=0 WS_DEBUG=1 \
  sbatch --nodes=32 --export=ALL scripts/ttt397.sbatch
# defaults kept: ROUTER=infera ROLLOUT_BATCH_SIZE=32 TRAIN_NODES=8 SGLANG_MEM_FRACTION=0.75
#   EVAL_INTERVAL=1000 EVAL_FROM_STEP=10 TARGET=0.69 SESSION_WORKERS=32 MILES_SESSION_REQUEST_TIMEOUT=600
# $TTT_DIR/save_interval contained 0 -> SAVE_INTERVAL=0 (load only, no saves)
```

How each value is known:
- **`--nodes=32`:** 32 hosts and Ray GPUs=256. The sbatch header defaults to 16.
- **`NUM_ROLLOUT=10`:** `--num-rollout 10` in the args.
- **`MAX_CHAIN=0`:** no `chain-*` file in the run directory, so the job didn't submit a successor.
- **`WS_DEBUG=1`:** `logs/wsdebug-656867-r0/` exists.
- **No saves:** the args show `save None`, and `$TTT_DIR/save_interval` contains `0`.
- **`skip_base_eval=1`:** set by the sbatch because `SKIP_EVAL_BEFORE_TRAIN` was given or the base eval was already in `evals.tsv`. The args show `--skip-eval-before-train`.

The full `train_async.py` command line is at the top of `logs/ttt397-656867-r0.head2000.log` (line 20). Its `--train-env-vars` hold the PYTHONPATH.

## What calls what

`ttt397.sbatch` runs these on every node or the head node:
- `scripts/start_container.sh`, which calls `docker run` with `env.sh` and IMAGE;
- `miles/examples/primus/mlperf_rl_mi300/swe/launch_gym.sh`, which calls `start_gym.sh` and `gym_worker.sh`;
- `scripts/ray_cluster.sh`;
- `scripts/run_397b.sh` inside the head container, which sources `env.sh` and `swe/swe_args.sh` and uses `scripts/patches/*.py` and `scripts/ws_debug/sitecustomize.py`.

`swe_agent_function.py` is the agent and reward function loaded by `--custom-agent-function-path`.

## Files

- `scripts/`: `ttt397.sbatch`, `run_397b.sh`, `env.sh`, `start_container.sh`, `ray_cluster.sh`, `patches/`, and `ws_debug/sitecustomize.py`, all from `/shared_inference/yuankach/mlperf-rl/scripts`. None of them changed after the launch; their newest mtime is Dec 27 05:43 UTC.
- `miles-swe/`: `launch_gym.sh`, `start_gym.sh`, `gym_worker.sh`, `swe_args.sh`, `swe_agent_function.py`, and `gym_swe_agents_policy_base_url.patch`, from Miles `8e51ab0d1d`.
- `primus/`: `qwen3.5-397B-A17B-bf16-rl.yaml` (Miles `--primus-config`) and `qwen3_5_397B_A17B.yaml` (the untracked Primus model config).
- `logs/ttt397-656867-r0.head2000.log`: the first 2000 lines of the training log, with ANSI colors stripped. It holds the entrypoint command and the full args dump, which runs to line 1998.
- `logs/ttt-656867.out`: the sbatch driver log, with host list, rollout hosts, and phase timestamps.

## Paths that differ on Crusoe

The scripts hard-code `/shared_inference/yuankach/mlperf-rl` (`R`/`ROOT`), `/shared_inference/models`, `/shared_inference/yuankach/glm53`, and `/mnt/m2m_nobackup/yuankach-mlperf` (`LOCAL_ROOT`, node-local). The Slurm partition, account, and QoS in the sbatch header are specific to this cluster.
