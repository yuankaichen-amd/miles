---
title: MFMA operand and accumulator layouts on MI355X (gfx950), FlyDSL 0.3.2
kind: reference
gens: [gfx950]
verified: mfma_layouts.py on MI355X (PASS lines in VERIFIED.md)
---

# MFMA operand and accumulator layouts (gfx950)

An MFMA is one instruction executed by a whole wave (64 lanes). Each lane supplies a slice of A and of B in
its registers and receives a slice of C. Getting the slice-to-lane mapping right is the whole job when you
call the instruction directly; this card gives the mapping for the instructions you are most likely to need,
and `mfma_layouts.py` proves it (it loads exactly these slices, runs the MFMA, and compares C with torch).

Conventions: `C[m, n] = sum_k A[m, k] * B[n, k]`. B is stored N x K (each output column's weights are one
row), as in `x @ W.T`. `L` is the lane id `thread_idx.x % 64`.

## Addressing first: flat offsets into 2-D tensors

The examples address memory by flat element offset, `fx.slice(view, (None, fx.Int32(off)))`, through
`elem_view` in `mfma_layouts.py`. That helper rebuilds the buffer view over a 1-D layout before dividing it:

```python
buf = fx.rocdl.make_buffer_tensor(t)
flat = fx.make_view(fx.get_iter(buf), fx.make_layout(1 << 30, 1))
view = fx.logical_divide(flat, fx.make_layout(1, 1))
```

Do not divide the tensor's own layout instead. A 2-D torch tensor arrives as `(rows, cols):(ld, 1)`, and
indexing that mode with one integer is colexicographic: `off -> (off % rows, off // rows)`, i.e. address
`(off % rows) * ld + off // rows`. Everything compiles and runs, and every load and store lands on the wrong
element (1-D tensors happen to work, which hides it). If a layout test fails with large errors on random
data, check addressing before the MFMA tables: `mfma_layouts.py` prints an addressing PASS/FAIL line first.

## bf16 / f16, 16x16x32: `rocdl.mfma_f32_16x16x32_bf16` (and `_f16`)

| Operand | Per lane | Lane L holds |
|---|---|---|
| A (16 x 32) | 8 x bf16 = one 128-bit load | row `L % 16`, k = `(L // 16) * 8 + 0..7` |
| B (16 x 32, N x K) | 8 x bf16 | column n = `L % 16`, k = `(L // 16) * 8 + 0..7` |
| C (16 x 16, f32) | 4 x f32 | `acc[i]` is C[`(L // 16) * 4 + i`, `L % 16`] |

So with row-major A and B, each lane's operand is 16 contiguous bytes: one `BufferCopy128b` load at element
offset `row * K + k0 + (L // 16) * 8`. Bitcast the loaded `vector<4xi32>` to `vector<8xbf16>`.

```python
acc = rocdl.mfma_f32_16x16x32_bf16(Vec.make_type(4, fx.Float32), [a_v8bf16, b_v8bf16, acc, 0, 0, 0])
```
The trailing `0, 0, 0` are cbsz, abid and blgp (broadcast controls; leave them 0).

## Scaled f8/f6/f4, 16x16x128: `rocdl.mfma_scale_f32_16x16x128_f8f6f4`

| Operand | Per lane | Lane L holds |
|---|---|---|
| A, fp4 (16 x 128) | 32 elements = 16 bytes (`vector<4xi32>`) | row `L % 16`, k = `(L // 16) * 32 + 0..31` |
| A, fp8 e4m3 (16 x 128) | 32 elements = 32 bytes (`vector<8xi32>`) | row `L % 16`, bytes 0..15: k = `(L // 16) * 16 + 0..15`; bytes 16..31: k = `64 + (L // 16) * 16 + 0..15` |
| B (16 x 128, N x K) | same as A for its format | column n = `L % 16`, same k as A |
| scale A, scale B | one int32 each | the e8m0 exponent for (row or column `L % 16`, k block `L // 16`, i.e. k `32 * (L // 16) + 0..31`) |
| C (16 x 16, f32) | 4 x f32 | same as above: `acc[i]` is C[`(L // 16) * 4 + i`, `L % 16`] |

- **Formats** (cbsz for A, blgp for B; they may differ): 0 = fp8 e4m3, 1 = fp8 e5m2 (bf8), 2 = fp6 e2m3,
  3 = fp6 e3m2, 4 = fp4 e2m1.
- **Packing.** fp4: two values per byte, element 2j in the low nibble. Within a lane, element order follows
  k, so a row-major packed array gives each lane 16 contiguous bytes.
- **fp8 is not "32 consecutive k per lane".** Each lane loads two 16-byte pieces, 64 bytes apart in the row.
  So a lane's data spans two k blocks, and its own scale is not the one applied to its data: the hardware
  applies the scale of (row, block j) supplied by lane `16 * j + row`. A k permutation shared by A and B
  gives the right answer with unit scales and a wrong one with real block scales, so test layouts with
  random scales. Verified for e4m3 only; e5m2 and the fp6 formats (24 bytes per lane) are not covered here, so probe them the same way.
- **Scales.** Block scaling with one 8-bit e8m0 exponent per 32 consecutive k of one row (the MX formats).
  Value = `2 ** (e - 127)`; 127 means 1.0. Each lane passes the exponent of its own (row, k block) in an
  int32; `opsel` (0..3, a compile-time constant) says which byte of that int32 to read. If 4 consecutive
  exponents of a row sit in one dword, either pick with opsel when every lane wants the same byte, or shift
  the lane's byte to bit 0 and use opsel 0 (what `scaled_fp4_gemm.py` does).
- Unscaled use: pass 127 (0x7F) as both scales.

```python
acc = rocdl.mfma_scale_f32_16x16x128_f8f6f4(
    Vec.make_type(4, fx.Float32), [a, b, acc, fmt_a, fmt_b, opsel_a, scale_a_i32, opsel_b, scale_b_i32])
```

There is also a 32x32x64 scaled form (`mfma_scale_f32_32x32x64_f8f6f4`, 16 f32 accumulators per lane);
probe its layout the same way `mfma_layouts.py` does before relying on it.

## How to find a layout yourself

Write a one-wave kernel that loads A and B by your guessed mapping, runs one MFMA, stores C by your guessed
accumulator mapping, and compare with `A.float() @ B.float().T` on random data. Random data catches
permutations that an all-ones probe would not. `mfma_layouts.py` is that test for the three cases above.

Compare against a float64 reference with an error bound relative to `|A| @ |B|.T`, not a fixed atol or an
rtol on C: with block scales the terms reach 1e5, so a different accumulation order moves an output that
happens to cancel to near zero by more than any fixed atol, while a wrong mapping is off by whole terms.
Keep fp8 subnormals (|x| < 2**-6) out of layout tests so the result does not depend on how they are handled.

## Related

- `scaled_fp4_gemm.md`: a complete MXFP4 GEMM on the scaled MFMA.
- `bf16_dequant_gemm.md`: dequantize to bf16 in registers, then the bf16 MFMA.
- Hardware background: `/kb/hardware/mi350_matrix_core.md`.
