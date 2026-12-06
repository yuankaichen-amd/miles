---
title: Dequantize to bf16 in registers, then the bf16 MFMA (FlyDSL 0.3.2, gfx950)
kind: reference
gens: [gfx950]
verified: bf16_dequant_gemm.py on MI355X (PASS lines in VERIFIED.md)
---

# bf16 MFMA after dequant

When one operand is bf16 (or fp16) and the other is quantized (fp4/fp6/fp8 with scales, int8 with a scale,
...), a simple and robust path is: load the quantized values, convert them to bf16 in registers, and use the
bf16 MFMA. `bf16_dequant_gemm.py` does this for bf16 activations x MXFP4 weights.

- **Instruction:** `v_mfma_f32_16x16x32_bf16`, 8 bf16 of A and 8 of B per lane (`mfma_layouts.md`).
- **Per 32-wide k step, per lane:** a 128-bit load of A (8 bf16), a 32-bit load of the weight codes (the 8
  fp4 values this lane feeds the MFMA = 4 bytes), and the scale byte for that k block.
- **Decode e2m1 without a table**, building f32 bits with integer ops:

```python
s, e, m = (x >> 3) & 1, (x >> 1) & 3, x & 1
normal = (s << 31) | ((e + 126) << 23) | (m << 22)     # 1.m * 2**(e-1)
sub    = (s << 31) | ((m * 126) << 23)                  # e == 0: 0 or 0.5
val = (e == 0).select(sub, normal).bitcast(fx.Float32) * scale     # scale = (e8m0 << 23).bitcast(f32)
w_bf16 = val.to(fx.BFloat16)
```

- Pack the 8 bf16 with `Vec.from_elements(..., fx.BFloat16)` and issue the MFMA.

## When to choose it

| Situation | Path |
|---|---|
| Both operands MXFP4 or MX fp8 e4m3 | scaled MFMA (`scaled_fp4_gemm.md`, layouts in `mfma_layouts.md`): no decode at all. fp6 and e5m2 are not verified here: probe first |
| fp8 x fp8, per-tensor or per-channel scale | the scaled MFMA with unit block scales (127), then apply the scales to C. The unscaled fp8 MFMA's lane layout is not covered here |
| bf16 x quantized weights | this card, or quantize the activations on the fly and use the scaled MFMA |
| int8 x int8 | `mfma_i32_16x16x32_i8`, then scale the int32 result |

Dequantizing costs ALU work per weight per output tile that uses it; amortize it by reusing each decoded
weight for many rows of A (more rows per workgroup, or decode once into LDS and share across waves).

## Related

- `mfma_layouts.md`, `scaled_fp4_gemm.md`, `split_k.md`.
