---
title: MXFP4 GEMM on the gfx950 scaled MFMA (16x16x128 f8f6f4), FlyDSL 0.3.2
kind: reference
gens: [gfx950]
verified: scaled_fp4_gemm.py on MI355X (PASS lines in VERIFIED.md)
---

# MXFP4 GEMM with the scaled MFMA

gfx950 multiplies 4-, 6- and 8-bit floats directly, with the block scales applied inside the instruction:
`v_mfma_scale_f32_16x16x128_f8f6f4`. One instruction does a 16 x 16 x 128 product, which is 4x the K of the
bf16 16x16x32 MFMA per issue. For MX-format operands (e2m1 values plus one e8m0 exponent per 32 k), there is
no need to dequantize: load the packed bytes and the exponents and hand both to the MFMA.

`scaled_fp4_gemm.py` is a complete, verified kernel:

- **Data.** `A` codes `uint8[M, K/2]` + scales `uint8[M, K/32]`; `B` likewise as `[N, K/2]` and `[N, K/32]`
  (B is N x K). Output f32 `[M, N]`.
- **Work split.** Grid `(M/16, N/16)`, one wave per 16 x 16 tile of C, K walked in steps of 128 (one MFMA per
  step), accumulating in the 4 f32 registers per lane.
- **Per step, per lane:** one 128-bit load of A (16 bytes = 32 fp4 of row `L % 16`), one of B, and one 32-bit
  load of each operand's scales: the 4 exponents of one row for one 128-wide step are 4 consecutive bytes. The
  lane shifts its own byte (k block `L // 16`) to bit 0 and passes opsel 0.
- Output store follows the accumulator layout in `mfma_layouts.md`.

```python
for ks in range_constexpr(K // 128):
    a = load_128b(A, a_row * (K // 2) + ks * 64 + kblk * 16)       # kblk = L // 16
    b = load_128b(B, b_row * (K // 2) + ks * 64 + kblk * 16)
    sa = load_32b(SA, a_row * (K // 32) + ks * 4).shrui(kblk * 8)
    sb = load_32b(SB, b_row * (K // 32) + ks * 4).shrui(kblk * 8)
    acc = rocdl.mfma_scale_f32_16x16x128_f8f6f4(v4f32, [a, b, acc, 4, 4, 0, sa, 0, sb])   # 4 = fp4 e2m1
```

## What it leaves out (where speed comes from)

This kernel is the correct skeleton, not a fast one. The usual next steps, each measurable on its own:

- **Bigger tiles per workgroup:** several waves, each owning one or more 16 x 16 (or 32 x 32) accumulators,
  so every loaded A row and B column feeds more than one MFMA.
- **Stage through LDS** and double-buffer, so global loads for step k+1 overlap the MFMAs of step k (on
  gfx950, `BufferLoadAsyncLDS*` / `GlobalLoadAsyncLDS*` copy global to LDS without passing through VGPRs).
- **fp8 operands** are 32 bytes per lane (`vector<8xi32>`) as two 16-byte loads 64 bytes apart in the row,
  not one contiguous 32-byte piece; the fp8 row of the table in `mfma_layouts.md` gives the k mapping.
- **Split K** when M x N gives too few tiles to fill 256 CUs (`split_k.md`).
- **Mixed formats:** cbsz and blgp are independent, so e.g. fp8 activations x fp4 weights is one instruction
  (A format 0, B format 4) with each side's own scales; each side is loaded with its own format's layout. The examples do not exercise mixed formats; check one with
  random data and random scales before relying on it.

## Related

- `mfma_layouts.md` (lane mappings and format codes), `bf16_dequant_gemm.md` (the dequantize-first path).
