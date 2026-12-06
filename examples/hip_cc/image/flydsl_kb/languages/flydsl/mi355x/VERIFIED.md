---
title: Verification record for the mi355x FlyDSL cards
kind: record
gens: [gfx950]
---

# Verification record

Every example here was run on one MI355X (gfx950) in the AKA MI355X runtime image (FlyDSL 0.3.2, torch 2.11.0
ROCm 10.0) from a self-checking bundle (`run_all.sh`, exit 0 only if every check passes). Each line is the example's
own PASS output: the error against a torch reference on random data.

The files here are byte-identical to the bundle of run 386884 (2026-12-05, OVERALL PASS), except `launch_cost.md`,
whose table holds the numbers measured in run 385895 (2026-12-05).

| Example | Check | Result (run 386884) |
|---|---|---|
| `mfma_layouts.py` | `elem_view` addressing (lane -> flat element of a 2-D tensor) | PASS |
| | bf16 16x16x32 MFMA, operand and accumulator layout | PASS |
| | scaled fp4 e2m1 16x16x128 MFMA with random e8m0 block scales | PASS |
| | scaled fp8 e4m3 16x16x128 MFMA with random e8m0 block scales, against float64 | PASS, max error 1.59e-5 of `\|A\| @ \|B\|.T` (bound 1e-3) |
| | fp8 A-side and B-side k-chunk probes (which scale block each k chunk gets) | PASS |
| | fp8 subnormal probe | PASS |
| `scaled_fp4_gemm.py` | MXFP4 GEMM, M16 N16 K128 / M64 N128 K512 / M48 N80 K1024 | PASS (all 3) |
| `bf16_dequant_gemm.py` | bf16 x MXFP4 dequantize-then-MFMA GEMM, 3 shapes | PASS (all 3) |
| `split_k_gemm.py` | split-K two-pass and atomic, 3 shapes each (S = 2, 8, 16) | PASS (all 6) |
| `launch_cost.py` | host launch cost (table in `launch_cost.md`, run 385895) | measured |
| `/kb/tools/bench.py` | `--model`, `--model --graph`, `--ref/--inputs` on a known-equal kernel (run 385895) | 0.996x / 0.984x / 0.995x geomean |
| | a planted mismatch must exit 1 | caught |

Not verified, so not given here: e5m2 and fp6 operands of the scaled MFMA, mixed formats (e.g. fp8 x fp4), the
unscaled fp8 MFMA, and the 32x32x64 scaled form. Probe them as `mfma_layouts.md` describes before relying on them.
