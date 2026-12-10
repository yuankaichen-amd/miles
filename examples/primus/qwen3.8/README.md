# Qwen3.8-27B on the Primus / FlyDSL RL stack: validation

Qwen3.8-27B (HF `qwen3_5`: 48 gated-delta-net + 16 gated full-attention layers, dense) trains through
`--primus-config examples/primus/qwen3.8-27B-bf16-rl.yaml` with Miles' Qwen3.5 spec, `--ref-load` a torch_dist made
by `tools/convert_hf_to_torch_dist.py`, and `--megatron-to-hf-mode raw`. Nothing here is arch-specific; the one
arch-dependent piece is fla's CP GDN autotune, handled per GPU by `patch_fla_cp_autotune.sh`.

| Cluster | GPU | Image |
|---|---|---|
| useocp | MI300X (gfx942, 192 GB, 64 KB LDS) | `rocm/sgl-dev:miles-rocm10-mi30x-20261001` |
| Crusoe | MI355X (gfx950, 288 GB, 160 KB LDS) | `rocm/sgl-dev:miles-rocm10-mi35x-20261001` |

## Steps (`validate_steps.sh`, one 8-GPU node, inside the container)

| Step | Checks | Pass |
|---|---|---|
| `probe` | arch, LDS, fla CP patch decision, which fla CP configs fit | `stock autotune ... has a fitting config: True`, or the patch applied |
| `convert` | HF -> torch_dist with this checkout (8 GPUs) | rc 0 |
| `logits` | Megatron vs HF, 3 prompts packed THD, with and without `--primus-config` | `logits_*.json`: top-1 agree >= 0.98, mean logprob diff <= 0.02, CE within 0.01 |
| `export` | torch_dist -> HF | rc 0 |
| `compare` | export vs original, tensor by tensor | `roundtrip.json`: `ok: true` (only `model.visual` and `mtp` missing) |
| `serve` | SGLang serves the export plus the original's vision/MTP tensors (TP4, 128K) | `serve.json`: prompt logprob diff vs HF/Megatron <= 0.02 mean, `chat_correct: true` |

Results: `${OUT}/status.txt` (`<step> <rc>`), `${OUT}/<step>.log`, `${OUT}/*.json`.

## useocp (MI300X)

```bash
cd /home/yuankach/hip-cc/miles-qwen38   # branch cursor/qwen38-flydsl-rl-351c
sbatch --exclude=<bad nodes> examples/primus/qwen3.8/validate_qwen38.sbatch
# results: /shared_inference/yuankach/qwen38-rl/validate/<job>/
```

## Crusoe (MI355X; MI355 nodes only, never amd-di)

On one MI355X node from the GLM setup (`/shared_nfs/yuankach/runs/glm53-miles-rl/SETUP`: partition `amd-spur`,
account `amd-primus`, `--gres=gpu:8 --exclusive`, NCCL over TCP on `ens3`):

```bash
# login node: get the branch and the weights
git clone -b cursor/qwen38-flydsl-rl-351c ssh://git@ssh.github.com:443/yuankaichen-amd/miles.git /shared_nfs/yuankach/qwen38/miles
#   HF weights: hf download Qwen/Qwen3.8-27B --local-dir /shared_nfs/yuankach/qwen38/models/Qwen3.8-27B (on a compute node)

# compute node (srun --overlap into the allocation): container + local copy of the weights
L=/mnt/m2m_nobackup/yuankach/qwen38; mkdir -p $L
cp -r /shared_nfs/yuankach/qwen38/models/Qwen3.8-27B $L/
docker run -d --name qwen38_val --device=/dev/kfd --device=/dev/dri --group-add video --group-add render \
  --ipc=host --network=host --shm-size=64G --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
  -v /shared_nfs:/shared_nfs -v /mnt/m2m_nobackup/yuankach:/mnt/m2m_nobackup/yuankach \
  rocm/sgl-dev:miles-rocm10-mi35x-20261001 sleep infinity
docker exec \
  -e HF=$L/Qwen3.8-27B -e WORK=$L -e OUT=/shared_nfs/yuankach/qwen38/validate/$(date -u +%m%d%H%M) \
  -e MILES=/shared_nfs/yuankach/qwen38/miles -e PRIMUS_DIR=/shared_nfs/yuankach/Primus_Miles/Primus \
  -e SGLANG_DIR=/sgl-workspace/sglang/python \
  qwen38_val bash /shared_nfs/yuankach/qwen38/miles/examples/primus/qwen3.8/validate_steps.sh
docker rm -f qwen38_val
```

`PRIMUS_DIR` must contain the miles Primus bridge's expected modules (Primus `main` after #1230 works; the useocp
run used `glm53-rl-main-1172c5fa` @ `53f47da6c`). `STEPS="probe logits"` reruns a subset.

## fla CP autotune per arch

`patch_fla_cp_autotune.sh` (also run on every node by the RL sbatch through `NODE_PREP`) reads the GPU's LDS and
adds `num_stages=1` to fla's CP kernel candidates only below 70 KB (gfx942). On gfx950 it leaves fla unpatched;
`probe_fla_cp_lds.py` confirms a stock config fits. `FLA_CP_STAGE1=1` forces the patch, `=0` disables it.
