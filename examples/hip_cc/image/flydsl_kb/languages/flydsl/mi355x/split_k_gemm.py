"""Split-K for a GEMM with too few output tiles to fill the GPU: two-pass and atomic variants.

    python3 split_k_gemm.py            # PASS/FAIL per variant and shape, exits 1 on any FAIL

C[M, N] (f32) = A[M, K] (bf16) @ B[N, K].T (bf16). The grid is (M/16, N/16, S): workgroup z covers k in
[z*K/S, (z+1)*K/S) for its 16x16 tile, so S times more workgroups run, each with a shorter K loop.

    two-pass: each split writes an f32 partial tile to P[S, M, N]; a second kernel sums the S partials.
              Deterministic; costs an extra S*M*N*4 bytes of traffic and a second launch.
    atomic:   each split adds its partial tile into C with buffer atomic f32 add; C must start at zero.
              One launch, no workspace; the summation order (so the last bits) varies run to run.

See split_k.md for when it pays. One wave per tile, minimal, not tuned; M, N multiples of 16, K a
multiple of 32*S.
"""

import sys

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import fly
from flydsl._mlir.dialects import vector as mvec
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl.expr.typing import Vector as Vec

from mfma_layouts import WAVE, check, elem_view


def partial_tile(Av, Bv, lane, a_row, b_row, k_base, K, steps):
    """f32 accumulator (4 per lane) of A[a_row, k] . B[b_row, k] over `steps` 32-wide k steps from k_base."""
    ld = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.BFloat16)
    v4i32 = Vec.make_type(4, fx.Int32)
    v8bf16 = Vec.make_type(8, fx.BFloat16)
    k8 = (lane // fx.Index(16)) * fx.Index(8)
    acc = Vec.from_elements([fx.Float32(0.0) for _ in range_constexpr(4)], fx.Float32).ir_value()
    for ks in range_constexpr(steps):
        k = k_base + fx.Index(ks * 32) + k8
        a = fly.copy_atom_call_ssa([v4i32], ld, fx.slice(Av, (None, fx.Int32(a_row * fx.Index(K) + k))))
        b = fly.copy_atom_call_ssa([v4i32], ld, fx.slice(Bv, (None, fx.Int32(b_row * fx.Index(K) + k))))
        acc = rocdl.mfma_f32_16x16x32_bf16(Vec.make_type(4, fx.Float32),
                                           [mvec.bitcast(v8bf16, a), mvec.bitcast(v8bf16, b), acc, 0, 0, 0])
    return acc


def write_tile(atom, view, acc, lane, base, row_base, col_base, ld):
    accv = Vec(acc, (4,), fx.Float32)
    reg = fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Float32)
    row0 = row_base + (lane // fx.Index(16)) * fx.Index(4)
    col = col_base + lane % fx.Index(16)
    for i in range_constexpr(4):
        fx.memref_store_vec(Vec.from_elements([fx.Float32(accv[i])], fx.Float32), reg)
        fx.copy(atom, reg, fx.slice(view, (None, fx.Int32(base + (row0 + fx.Index(i)) * fx.Index(ld) + col))))


def build(M, N, K, S, atomic):
    assert M % 16 == 0 and N % 16 == 0 and K % (32 * S) == 0
    ksplit = K // S

    @flyc.kernel
    def splitk_tile(A: fx.Tensor, B: fx.Tensor, Out: fx.Tensor):
        lane = fx.Index(gpu.thread_idx.x) % fx.Index(WAVE)
        bm, bn, z = fx.Index(fx.block_idx.x), fx.Index(fx.block_idx.y), fx.Index(fx.block_idx.z)
        Av, Bv, Ov = elem_view(A), elem_view(B), elem_view(Out)
        a_row = bm * fx.Index(16) + lane % fx.Index(16)
        b_row = bn * fx.Index(16) + lane % fx.Index(16)
        acc = partial_tile(Av, Bv, lane, a_row, b_row, z * fx.Index(ksplit), K, ksplit // 32)
        if fx.const_expr(atomic):
            atom = fx.make_copy_atom(fx.rocdl.BufferAtomicAdd(fx.Float32), fx.Float32)
            write_tile(atom, Ov, acc, lane, fx.Index(0), bm * fx.Index(16), bn * fx.Index(16), N)
        else:
            atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
            write_tile(atom, Ov, acc, lane, z * fx.Index(M * N), bm * fx.Index(16), bn * fx.Index(16), N)

    @flyc.kernel
    def reduce_splits(P: fx.Tensor, C: fx.Tensor):
        i = fx.Index(fx.block_idx.x) * fx.Index(256) + fx.Index(gpu.thread_idx.x)
        Pv, Cv = elem_view(P), elem_view(C)
        ld = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
        reg = fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Float32)
        total = fx.Float32(0.0)
        for s in range_constexpr(S):
            fx.copy(ld, fx.slice(Pv, (None, fx.Int32(fx.Index(s * M * N) + i))), reg)
            total = total + fx.Float32(Vec(fx.memref_load_vec(reg), (1,), fx.Float32)[0])
        fx.memref_store_vec(Vec.from_elements([total], fx.Float32), reg)
        fx.copy(ld, reg, fx.slice(Cv, (None, fx.Int32(i))))

    @flyc.jit
    def launch(A: fx.Tensor, B: fx.Tensor, P: fx.Tensor, C: fx.Tensor):
        grid = (M // 16, N // 16, S)
        if fx.const_expr(atomic):
            splitk_tile(A, B, C).launch(grid=grid, block=(WAVE, 1, 1))
        else:
            splitk_tile(A, B, P).launch(grid=grid, block=(WAVE, 1, 1))
            reduce_splits(P, C).launch(grid=((M * N + 255) // 256, 1, 1), block=(256, 1, 1))

    return launch


def compile_smoke():
    M, N, K, S = 32, 64, 512, 4
    A, B = torch.zeros(M, K, dtype=torch.bfloat16), torch.zeros(N, K, dtype=torch.bfloat16)
    for atomic in (False, True):
        build(M, N, K, S, atomic)(A, B, torch.zeros(S, M, N), torch.zeros(M, N))


def run(M, N, K, S, atomic, gen):
    A = torch.randn(M, K, generator=gen).to(torch.bfloat16)
    B = torch.randn(N, K, generator=gen).to(torch.bfloat16)
    P = torch.empty(S, M, N, device="cuda")
    C = torch.zeros(M, N, device="cuda")       # the atomic variant accumulates into C, so it must start at 0
    build(M, N, K, S, atomic)(A.cuda(), B.cuda(), P, C)
    torch.cuda.synchronize()
    name = f"split-K {'atomic' if atomic else 'two-pass'} M={M} N={N} K={K} S={S}"
    return check(name, C.cpu(), A.float() @ B.float().T, 1e-2, 1e-3)


def main():
    gen = torch.Generator().manual_seed(3)
    ok = True
    for atomic in (False, True):
        ok &= run(16, 16, 256, 2, atomic, gen)
        ok &= run(32, 80, 3840, 8, atomic, gen)
        ok &= run(16, 48, 2048, 16, atomic, gen)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
