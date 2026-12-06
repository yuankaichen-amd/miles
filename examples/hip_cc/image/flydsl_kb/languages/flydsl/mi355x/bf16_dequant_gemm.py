"""bf16 activations x MXFP4 weights: dequantize the weights to bf16 in registers, then the bf16 MFMA.

    python3 bf16_dequant_gemm.py       # PASS/FAIL per shape, exits 1 on any FAIL

C[M, N] (f32) = A[M, K] (bf16) @ dequant(W)[N, K].T with
    W codes  uint8 [N, K/2]   two e2m1 values per byte, element 2j in the low nibble
    W scales uint8 [N, K/32]  one e8m0 exponent per 32 consecutive k

This is the alternative to the scaled MFMA (scaled_fp4_gemm.py) when one operand is not low precision or
the scaled path does not fit. One wave per 16x16 tile, K in steps of 32 with v_mfma_f32_16x16x32_bf16;
each lane decodes the 8 weights it feeds to the MFMA (one dword of codes, one scale byte). Minimal, not
tuned. M, N multiples of 16, K a multiple of 32.

e2m1 decode without a table, into f32 bits:  s = x>>3, e = (x>>1)&3, m = x&1
    e > 0:  (s<<31) | ((e + 126) << 23) | (m << 22)      # 1.m * 2**(e-1)
    e == 0: (s<<31) | (m * 126 << 23)                    # 0 or 0.5
and the e8m0 scale 2**(se-127) is the f32 with bits se << 23 (se in 1..254).
"""

import sys

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import fly
from flydsl._mlir.dialects import vector as mvec
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from mfma_layouts import WAVE, check, e8m0_random, elem_view, fp4_pack, fp4_random
from scaled_fp4_gemm import store_tile


def decode_e2m1(x):
    """x: fx.Int32 holding one code in its low 4 bits -> fx.Float32 value."""
    s = (x >> 3) & 1
    e = (x >> 1) & 3
    m = x & 1
    normal = (s << 31) | ((e + 126) << 23) | (m << 22)
    sub = (s << 31) | ((m * 126) << 23)
    return (e == 0).select(sub, normal).bitcast(fx.Float32)


def build(M, N, K):
    assert M % 16 == 0 and N % 16 == 0 and K % 32 == 0
    w_row_bytes, w_row_scales = K // 2, K // 32

    @flyc.kernel
    def dequant_gemm_tile(A: fx.Tensor, W: fx.Tensor, SW: fx.Tensor, C: fx.Tensor):
        lane = fx.Index(gpu.thread_idx.x) % fx.Index(WAVE)
        bm, bn = fx.Index(fx.block_idx.x), fx.Index(fx.block_idx.y)
        Av, Wv, SWv, Cv = elem_view(A), elem_view(W), elem_view(SW), elem_view(C)
        ld_a = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.BFloat16)
        ld_w = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Int8)
        v4i32 = Vec.make_type(4, fx.Int32)
        v8bf16 = Vec.make_type(8, fx.BFloat16)
        k8 = (lane // fx.Index(16)) * fx.Index(8)        # this lane's 8 k values within a 32-wide step
        a_row = bm * fx.Index(16) + lane % fx.Index(16)
        w_row = bn * fx.Index(16) + lane % fx.Index(16)
        acc = Vec.from_elements([fx.Float32(0.0) for _ in range_constexpr(4)], fx.Float32).ir_value()
        for ks in range_constexpr(K // 32):
            a = fly.copy_atom_call_ssa(
                [v4i32], ld_a, fx.slice(Av, (None, fx.Int32(a_row * fx.Index(K) + fx.Index(ks * 32) + k8))))
            codes = fx.Int32(fly.copy_atom_call_ssa(
                [T.i32], ld_w,
                fx.slice(Wv, (None, fx.Int32(w_row * fx.Index(w_row_bytes) + fx.Index(ks * 16) + k8 // fx.Index(2))))))
            # Scale byte of (w_row, k block ks), read as its aligned dword: rows need not start on a dword
            # boundary (K/32 % 4 != 0), and an unaligned dword read at the last row runs past the tensor.
            sbyte = w_row * fx.Index(w_row_scales) + fx.Index(ks)
            sword = fx.Int32(fly.copy_atom_call_ssa(
                [T.i32], ld_w, fx.slice(SWv, (None, fx.Int32(sbyte - sbyte % fx.Index(4))))))
            scale = ((sword.shrui(fx.Int32((sbyte % fx.Index(4)) * fx.Index(8))) & 0xFF) << 23).bitcast(fx.Float32)
            w = [(decode_e2m1((codes >> (4 * j)) & 0xF) * scale).to(fx.BFloat16) for j in range_constexpr(8)]
            b = Vec.from_elements(w, fx.BFloat16).ir_value()
            acc = rocdl.mfma_f32_16x16x32_bf16(Vec.make_type(4, fx.Float32),
                                               [mvec.bitcast(v8bf16, a), b, acc, 0, 0, 0])
        store_tile(Cv, acc, lane, bm * fx.Index(16), bn * fx.Index(16), N)

    @flyc.jit
    def launch(A: fx.Tensor, W: fx.Tensor, SW: fx.Tensor, C: fx.Tensor):
        dequant_gemm_tile(A, W, SW, C).launch(grid=(M // 16, N // 16, 1), block=(WAVE, 1, 1))

    return launch


def compile_smoke():
    M, N, K = 32, 48, 256
    build(M, N, K)(torch.zeros(M, K, dtype=torch.bfloat16), torch.zeros(N, K // 2, dtype=torch.uint8),
                   torch.zeros(N, K // 32, dtype=torch.uint8), torch.zeros(M, N))


def run(M, N, K, gen):
    A = torch.randn(M, K, generator=gen).to(torch.bfloat16)
    cw, vw = fp4_random(N, K, gen)
    ew, sw = e8m0_random(N, K // 32, gen)
    C = torch.zeros(M, N, device="cuda")
    build(M, N, K)(A.cuda(), fp4_pack(cw).cuda(), ew.cuda(), C)
    torch.cuda.synchronize()
    # fp4 x e8m0 is exact in bf16 for these exponents, so the reference differs only in summation order.
    ref = A.float() @ (vw * sw.repeat_interleave(32, 1)).T
    return check(f"bf16 x mxfp4 dequant gemm M={M} N={N} K={K}", C.cpu(), ref, 2e-2, 2e-3)


def main():
    gen = torch.Generator().manual_seed(2)
    ok = all([run(16, 16, 32, gen), run(64, 96, 256, gen), run(32, 48, 1024, gen)])
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
