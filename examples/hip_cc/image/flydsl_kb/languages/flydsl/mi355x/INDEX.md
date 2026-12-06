---
title: FlyDSL 0.3.2 on MI355X (gfx950), matrix cores, split-K, launch cost
kind: index
gens: [gfx950]
---

# FlyDSL on MI355X: reference cards with runnable, verified examples

Each card has a `.py` next to it that runs on an MI355X and checks itself against torch (it prints PASS or
FAIL). They are minimal and correct, not tuned. Copy what you need into your own kernel.

| Question | Card | Example |
|---|---|---|
| Which lane holds which element of A, B and C for an MFMA? | `mfma_layouts.md` | `mfma_layouts.py` |
| How do I multiply MXFP4 or MX fp8 (e4m3) operands with the block scales applied in hardware? | `scaled_fp4_gemm.md` | `scaled_fp4_gemm.py` |
| One operand is bf16 and the other quantized: dequantize, then MFMA | `bf16_dequant_gemm.md` | `bf16_dequant_gemm.py` |
| My GEMM has few output tiles; how do I use all 256 CUs? | `split_k.md` | `split_k_gemm.py` |
| How much does a kernel launch cost on the host, and how do I cut it? | `launch_cost.md` | `launch_cost.py` |
| How do I time my kernel against the reference fairly? | `/kb/tools/bench.md` | `/kb/tools/bench.py` |

To run an example on the GPU: copy it (and `mfma_layouts.py`, which the others import) into `scratch/`,
then `aka-eval run -f scratch -- python3 scratch/<example>.py`.
