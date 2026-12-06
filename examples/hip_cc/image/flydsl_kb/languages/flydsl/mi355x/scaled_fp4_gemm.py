"""MXFP4 x MXFP4 GEMM with the gfx950 scaled MFMA (v_mfma_scale_f32_16x16x128_f8f6f4), checked against torch.

    python3 scaled_fp4_gemm.py         # PASS/FAIL per shape, exits 1 on any FAIL

C[M, N] (f32) = dequant(A)[M, K] @ dequant(B)[N, K].T, where each operand is
    codes  uint8 [rows, K/2]   two e2m1 values per byte, element 2j in the low nibble
    scales uint8 [rows, K/32]  one e8m0 exponent per 32 consecutive k (value 2**(e-127))

One wave computes one 16x16 tile of C and walks K in steps of 128 (one MFMA per step). This is the minimal
correct structure, not a tuned kernel: no LDS staging, no double buffering, one wave per workgroup. M and N
must be multiples of 16 and K a multiple of 128 (no edge masking). Layouts: mfma_layouts.md.
"""

import sys

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import fly
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from mfma_layouts import FMT_FP4_E2M1, WAVE, check, e8m0_random, elem_view, fp4_pack, fp4_random


def store_tile(C, acc, lane, row_base, col_base, ldc):
    accv = Vec(acc, (4,), fx.Float32)
    reg = fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Float32)
    st = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
    row0 = row_base + (lane // fx.Index(16)) * fx.Index(4)
    col = col_base + lane % fx.Index(16)
    for i in range_constexpr(4):
        fx.memref_store_vec(Vec.from_elements([fx.Float32(accv[i])], fx.Float32), reg)
        fx.copy(st, reg, fx.slice(C, (None, fx.Int32((row0 + fx.Index(i)) * fx.Index(ldc) + col))))


def build(M, N, K):
    assert M % 16 == 0 and N % 16 == 0 and K % 128 == 0
    row_bytes, row_scales = K // 2, K // 32

    @flyc.kernel
    def fp4_gemm_tile(A: fx.Tensor, SA: fx.Tensor, B: fx.Tensor, SB: fx.Tensor, C: fx.Tensor):
        lane = fx.Index(gpu.thread_idx.x) % fx.Index(WAVE)
        bm, bn = fx.Index(fx.block_idx.x), fx.Index(fx.block_idx.y)
        Av, Bv, SAv, SBv, Cv = elem_view(A), elem_view(B), elem_view(SA), elem_view(SB), elem_view(C)
        ld128 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Int8)
        ld32 = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Int8)
        v4i32 = Vec.make_type(4, fx.Int32)
        kblk = lane // fx.Index(16)                       # which 32-wide k block of the 128 this lane holds
        a_row = bm * fx.Index(16) + lane % fx.Index(16)
        b_row = bn * fx.Index(16) + lane % fx.Index(16)
        # The 4 scales of one row and one 128-wide k step are 4 consecutive bytes = one aligned dword.
        # Shift this lane's byte down to bit 0 and use opsel 0 (the MFMA reads only the selected byte).
        shift = fx.Int32(kblk * fx.Index(8))
        acc = Vec.from_elements([fx.Float32(0.0) for _ in range_constexpr(4)], fx.Float32).ir_value()
        for ks in range_constexpr(K // 128):
            a_off = a_row * fx.Index(row_bytes) + fx.Index(ks * 64) + kblk * fx.Index(16)
            b_off = b_row * fx.Index(row_bytes) + fx.Index(ks * 64) + kblk * fx.Index(16)
            a = fly.copy_atom_call_ssa([v4i32], ld128, fx.slice(Av, (None, fx.Int32(a_off))))
            b = fly.copy_atom_call_ssa([v4i32], ld128, fx.slice(Bv, (None, fx.Int32(b_off))))
            sa_word = fly.copy_atom_call_ssa(
                [T.i32], ld32, fx.slice(SAv, (None, fx.Int32(a_row * fx.Index(row_scales) + fx.Index(ks * 4)))))
            sb_word = fly.copy_atom_call_ssa(
                [T.i32], ld32, fx.slice(SBv, (None, fx.Int32(b_row * fx.Index(row_scales) + fx.Index(ks * 4)))))
            sa = fx.Int32(sa_word).shrui(shift)
            sb = fx.Int32(sb_word).shrui(shift)
            acc = rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                Vec.make_type(4, fx.Float32), [a, b, acc, FMT_FP4_E2M1, FMT_FP4_E2M1, 0, sa, 0, sb])
        store_tile(Cv, acc, lane, bm * fx.Index(16), bn * fx.Index(16), N)

    @flyc.jit
    def launch(A: fx.Tensor, SA: fx.Tensor, B: fx.Tensor, SB: fx.Tensor, C: fx.Tensor):
        fp4_gemm_tile(A, SA, B, SB, C).launch(grid=(M // 16, N // 16, 1), block=(WAVE, 1, 1))

    return launch


def compile_smoke():
    M, N, K = 32, 48, 256
    u8 = lambda r, c: torch.zeros(r, c, dtype=torch.uint8)  # noqa: E731
    build(M, N, K)(u8(M, K // 2), u8(M, K // 32), u8(N, K // 2), u8(N, K // 32), torch.zeros(M, N))


def run(M, N, K, gen):
    ca, va = fp4_random(M, K, gen)
    cb, vb = fp4_random(N, K, gen)
    ea, sa = e8m0_random(M, K // 32, gen)
    eb, sb = e8m0_random(N, K // 32, gen)
    C = torch.zeros(M, N, device="cuda")
    build(M, N, K)(fp4_pack(ca).cuda(), ea.cuda(), fp4_pack(cb).cuda(), eb.cuda(), C)
    torch.cuda.synchronize()
    ref = (va * sa.repeat_interleave(32, 1)) @ (vb * sb.repeat_interleave(32, 1)).T
    return check(f"mxfp4 gemm M={M} N={N} K={K}", C.cpu(), ref, 1e-2, 1e-4)


def main():
    gen = torch.Generator().manual_seed(1)
    ok = all([run(16, 16, 128, gen), run(64, 128, 512, gen), run(48, 80, 1024, gen)])
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
