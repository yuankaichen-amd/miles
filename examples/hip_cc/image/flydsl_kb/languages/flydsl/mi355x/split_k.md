---
title: Split-K reduction for GEMMs with few output tiles (FlyDSL 0.3.2, MI355X)
kind: reference
gens: [gfx950]
verified: split_k_gemm.py on MI355X (PASS lines in VERIFIED.md)
---

# Split-K

A GEMM assigns one workgroup per output tile. MI355X has **256 CUs**, so when `(M / BM) * (N / BN)` is well
under 256 (small M, as in decode-time matmuls, or a small N), most CUs sit idle while a few walk a long K
loop. Split-K cuts K into S slices and gives each slice its own workgroup, multiplying the parallelism by S;
the S partial tiles are then summed.

## Two ways to sum the partials (`split_k_gemm.py` has both, verified)

| | two-pass | atomic |
|---|---|---|
| Kernel 1 | each split writes an f32 partial tile to `P[S, M, N]` | each split adds its tile into C with `BufferAtomicAdd(fx.Float32)` |
| Kernel 2 | sum the S partials (and convert/epilogue) into C | none |
| Extra memory | `S * M * N * 4` bytes written and read | none, but C must be zeroed first |
| Determinism | yes | no: summation order varies, so low bits differ run to run |
| Epilogue (bias, activation, cast) | natural in kernel 2 | needs a separate pass, or must commute with the sum |

```python
bm, bn, z = block_idx.x, block_idx.y, block_idx.z
acc = partial_tile(A, B, a_row, b_row, k_base=z * (K // S), steps=K // S // 32)
# two-pass: store acc to P[z]; atomic: fx.copy(make_copy_atom(rocdl.BufferAtomicAdd(fx.Float32), fx.Float32), ...)
```

## Choosing S

- Aim for at least 1 to 2 workgroups per CU: `tiles * S >= 256` to `512`.
- Keep each split's K long enough to amortize the tile's setup and epilogue (a few hundred k at least).
- The two-pass workspace traffic is `2 * S * M * N * 4` bytes; when that rivals the A and B traffic
  (`2 * K * (M + N)` bytes for bf16), lower S or use atomics.
- The best S depends on shape and tile size; time a few values (`/kb/tools/bench.py`).

## Related

- `mfma_layouts.md`, `launch_cost.md` (the two-pass variant is two launches).
