"""MFMA operand and accumulator layouts on MI355X (gfx950), checked against torch.

    python3 mfma_layouts.py            # prints one PASS/FAIL line per instruction, exits 1 on any FAIL

One wave (64 lanes) runs one MFMA with every lane loading exactly the elements the layout below says it
owns, then stores its accumulator registers where the layout says they belong. If the layout were wrong,
C would not equal A @ B.T. See mfma_layouts.md for the tables.

    bf16 16x16x32   A[16,32], B[16,32] (B is N x K)   lane L: row/col L%16, k = (L//16)*8 + 0..7
    scaled 16x16x128 fp4 e2m1 (16 bytes per lane)      lane L: row/col L%16, k = (L//16)*32 + 0..31
    scaled 16x16x128 fp8 e4m3 (32 bytes per lane)      lane L: row/col L%16, k = (L//16)*16 + 0..15, then 64 + same
    scales (both)                                      lane L: e8m0 of row/col L%16, k block L//16 (k 32j..32j+31)
    accumulator (both, 4 x f32 per lane)              acc[i] -> C[(L//16)*4 + i, L%16]
"""

import math
import sys

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import fly
from flydsl._mlir.dialects import vector as mvec
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.utils.arith import _to_raw as _raw

WAVE = 64
FMT_FP8_E4M3, FMT_FP4_E2M1 = 0, 4


FLAT = 1 << 30


def elem_view(t):
    """A buffer tensor addressed by flat element offset: fx.slice(view, (None, fx.Int32(off))).

    The view is rebuilt over a 1-D layout FLAT:1 first. Dividing the tensor's own layout instead (e.g. a 2-D
    torch tensor, (rows, cols):(ld, 1)) makes the flat index colexicographic: off -> (off % rows, off // rows),
    i.e. address (off % rows) * ld + off // rows, which silently scrambles every access.
    """
    buf = fx.rocdl.make_buffer_tensor(t)
    flat = fx.make_view(fx.get_iter(buf), fx.make_layout(FLAT, 1))
    return fx.logical_divide(flat, fx.make_layout(1, 1))


def store_acc(C, acc, lane, ldc):
    """Write the 4 f32 accumulator registers of one 16x16 MFMA to C (row-major, leading dim ldc)."""
    accv = Vec(acc, (4,), fx.Float32)
    reg = fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Float32)
    st = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
    row0, col = (lane // fx.Index(16)) * fx.Index(4), lane % fx.Index(16)
    for i in range_constexpr(4):
        fx.memref_store_vec(Vec.from_elements([fx.Float32(accv[i])], fx.Float32), reg)
        fx.copy(st, reg, fx.slice(C, (None, fx.Int32((row0 + fx.Index(i)) * fx.Index(ldc) + col))))


def build_bf16():
    @flyc.kernel
    def k(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor):
        lane = fx.Index(gpu.thread_idx.x) % fx.Index(WAVE)
        Av, Bv, Cv = elem_view(A), elem_view(B), elem_view(C)
        ld = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.BFloat16)  # 8 x bf16 = 16 bytes
        v4i32 = Vec.make_type(4, fx.Int32)
        off = (lane % fx.Index(16)) * fx.Index(32) + (lane // fx.Index(16)) * fx.Index(8)
        a = fly.copy_atom_call_ssa([v4i32], ld, fx.slice(Av, (None, fx.Int32(off))))
        b = fly.copy_atom_call_ssa([v4i32], ld, fx.slice(Bv, (None, fx.Int32(off))))
        v8bf16 = Vec.make_type(8, fx.BFloat16)
        a8, b8 = mvec.bitcast(v8bf16, a), mvec.bitcast(v8bf16, b)
        c0 = Vec.from_elements([fx.Float32(0.0) for _ in range_constexpr(4)], fx.Float32).ir_value()
        acc = rocdl.mfma_f32_16x16x32_bf16(Vec.make_type(4, fx.Float32), [a8, b8, c0, 0, 0, 0])
        store_acc(Cv, acc, lane, 16)

    @flyc.jit
    def launch(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor):
        k(A, B, C).launch(grid=(1, 1, 1), block=(WAVE, 1, 1))

    return launch


def build_scaled(fmt):
    """fmt 0: fp8 e4m3 (32 bytes per lane). fmt 4: fp4 e2m1 (32 nibbles = 16 bytes per lane)."""
    nbytes = 32 if fmt == FMT_FP8_E4M3 else 16

    @flyc.kernel
    def k(A: fx.Tensor, B: fx.Tensor, SA: fx.Tensor, SB: fx.Tensor, C: fx.Tensor):
        lane = fx.Index(gpu.thread_idx.x) % fx.Index(WAVE)
        Av, Bv, Cv = elem_view(A), elem_view(B), elem_view(C)
        SAv, SBv = elem_view(SA), elem_view(SB)
        ld = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Int8)
        v4i32 = Vec.make_type(4, fx.Int32)
        # A and B are byte arrays of shape [16, 128 * bits / 8], row L%16. fp4: the lane's 16 bytes are the 32
        # consecutive k from (L//16)*32. fp8: its 32 bytes are two 16-k halves, k = (L//16)*16 + 0..15 and
        # 64 + (L//16)*16 + 0..15 (not 32 consecutive k).
        row_bytes = 128 * (8 if fmt == FMT_FP8_E4M3 else 4) // 8
        off = (lane % fx.Index(16)) * fx.Index(row_bytes) + (lane // fx.Index(16)) * fx.Index(16)

        def operand(view):
            lo = fly.copy_atom_call_ssa([v4i32], ld, fx.slice(view, (None, fx.Int32(off))))
            if nbytes == 16:
                return lo
            hi = fly.copy_atom_call_ssa([v4i32], ld, fx.slice(view, (None, fx.Int32(off + fx.Index(64)))))
            return Vec(lo).shuffle(Vec(hi), [0, 1, 2, 3, 4, 5, 6, 7]).ir_value()

        a, b = operand(Av), operand(Bv)
        # One e8m0 scale per (row, 32-wide k block): lane L supplies the scale of its own row and k block,
        # as an int32 whose low byte (opsel 0) is the e8m0 exponent.
        ld32 = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Int32)
        sidx = fx.Int32(lane)
        sa = fly.copy_atom_call_ssa([T.i32], ld32, fx.slice(SAv, (None, sidx)))
        sb = fly.copy_atom_call_ssa([T.i32], ld32, fx.slice(SBv, (None, sidx)))
        c0 = Vec.from_elements([fx.Float32(0.0) for _ in range_constexpr(4)], fx.Float32).ir_value()
        acc = rocdl.mfma_scale_f32_16x16x128_f8f6f4(
            Vec.make_type(4, fx.Float32), [a, b, c0, fmt, fmt, 0, sa, 0, sb])
        store_acc(Cv, acc, lane, 16)

    @flyc.jit
    def launch(A: fx.Tensor, B: fx.Tensor, SA: fx.Tensor, SB: fx.Tensor, C: fx.Tensor):
        k(A, B, SA, SB, C).launch(grid=(1, 1, 1), block=(WAVE, 1, 1))

    return launch


# ---- host-side helpers (also used by the other mi355x examples) ----

FP4_VALUES = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def fp4_random(rows, cols, gen):
    """Random e2m1 codes [rows, cols] (uint8 0..15) and their float values."""
    codes = torch.randint(0, 16, (rows, cols), generator=gen, dtype=torch.uint8)
    vals = FP4_VALUES[(codes & 7).long()] * torch.where(codes >= 8, -1.0, 1.0)
    return codes, vals


def fp4_pack(codes):
    """[rows, cols] codes -> [rows, cols/2] bytes; element 2j in the low nibble, 2j+1 in the high nibble."""
    return (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()


def e8m0_random(rows, blocks, gen, lo=120, hi=134):
    """Random e8m0 exponents (uint8) and their scale 2**(e-127)."""
    e = torch.randint(lo, hi, (rows, blocks), generator=gen, dtype=torch.int32)
    return e.to(torch.uint8), torch.pow(2.0, (e - 127).float())


def scales_per_lane(e):
    """[16 rows, 4 k-blocks] exponents -> int32[64], lane L = row L%16, block L//16, exponent in byte 0."""
    lane = torch.arange(64)
    return e[lane % 16, lane // 16].to(torch.int32).contiguous()


def build_addr_probe():
    """Lane L loads 4 x i32 (one 128-bit load) from a 2-D [16, 32] int32 tensor at flat offset
    (L % 16) * 32 + (L // 16) * 4 through elem_view and stores them to Y[L, 0..3] (2-D [64, 4])."""
    @flyc.kernel
    def k(X: fx.Tensor, Y: fx.Tensor):
        lane = fx.Index(gpu.thread_idx.x) % fx.Index(WAVE)
        Xv, Yv = elem_view(X), elem_view(Y)
        ld = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Int32)
        st = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Int32)
        off = (lane % fx.Index(16)) * fx.Index(32) + (lane // fx.Index(16)) * fx.Index(4)
        v = Vec(fly.copy_atom_call_ssa([Vec.make_type(4, fx.Int32)], ld, fx.slice(Xv, (None, fx.Int32(off)))),
                (4,), fx.Int32)
        reg = fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Int32)
        for j in range_constexpr(4):
            fx.memref_store_vec(Vec.from_elements([fx.Int32(v[j])], fx.Int32), reg)
            fx.copy(st, reg, fx.slice(Yv, (None, fx.Int32(lane * fx.Index(4) + fx.Index(j)))))

    @flyc.jit
    def launch(X: fx.Tensor, Y: fx.Tensor):
        k(X, Y).launch(grid=(1, 1, 1), block=(WAVE, 1, 1))

    return launch


def addr_probe(dev):
    """Addressing self-test: PASS, or print which flat elements each lane actually loaded."""
    X = torch.arange(16 * 32, dtype=torch.int32).reshape(16, 32)
    Y = torch.full((64, 4), -1, dtype=torch.int32, device=dev)
    build_addr_probe()(X.to(dev), Y)
    torch.cuda.synchronize()
    lane = torch.arange(64)
    want = ((lane % 16) * 32 + (lane // 16) * 4)[:, None] + torch.arange(4)
    got = Y.cpu()
    ok = torch.equal(got, want.to(torch.int32))
    print(f"{'PASS' if ok else 'FAIL'} elem_view addressing (lane -> flat element of a 2-D tensor)")
    if not ok:
        for L in [0, 1, 15, 16, 17, 31, 32, 63]:
            print(f"  lane {L:2d}: want {want[L].tolist()} got {got[L].tolist()}")
    return ok


def mfma_onehot_diagnose(dev):
    """Run on a bf16 failure: A = I (16 x 32, identity in the first 16 k), B[n, k] = n * 16 + k for k < 16, so
    C[m, n] must be B[n, m] = n * 16 + m; each wrong C value decodes to the (m', n') it actually came from."""
    A = torch.zeros(16, 32)
    A[:, :16] = torch.eye(16)
    B = torch.zeros(16, 32)
    B[:, :16] = torch.arange(16)[:, None] * 16 + torch.arange(16)
    C = torch.zeros(16, 16, device=dev)
    build_bf16()(A.to(torch.bfloat16).to(dev), B.to(torch.bfloat16).to(dev), C)
    torch.cuda.synchronize()
    got = C.cpu()
    want = B[:, :16].T
    bad = (got != want).nonzero().tolist()
    print(f"  one-hot probe: {len(bad)} of 256 outputs wrong (C[m, n] should be n*16+m)")
    for m, n in bad[:12]:
        v = got[m, n].item()
        src = f"(m'={int(v) % 16}, n'={int(v) // 16})" if v == int(v) and 0 <= v < 256 else "not a single product"
        print(f"    C[{m:2d},{n:2d}] = {v:g}, want {want[m, n].item():g}; came from {src}")


def fp8_chunk_diagnose(dev, side):
    """Which scale block the hardware applied to each 16-wide k chunk on one side ("A" or "B"): that side is all
    1.0 with scale 2**j on k block j; the other side's row c is 1.0 on k chunk c (c < 8) with unit scales. Then the
    output for chunk c is 16 * 2**(block applied to chunk c), and the correct answer is block c // 2."""
    ones = torch.ones(16, 128).to(torch.float8_e4m3fn)
    chunks = torch.zeros(16, 128)
    for c in range(8):
        chunks[c, 16 * c:16 * c + 16] = 1.0
    chunks = chunks.to(torch.float8_e4m3fn)
    e = torch.tensor([[127 + j for j in range(4)]] * 16, dtype=torch.uint8)
    unit = torch.full((64,), 127, dtype=torch.int32, device=dev)
    C = torch.zeros(16, 16, device=dev)
    A, B, sa, sb = (ones, chunks, scales_per_lane(e).to(dev), unit) if side == "A" else \
        (chunks, ones, unit, scales_per_lane(e).to(dev))
    build_scaled(FMT_FP8_E4M3)(A.view(torch.uint8).to(dev), B.view(torch.uint8).to(dev), sa, sb, C)
    torch.cuda.synchronize()
    got = C.cpu()[0, :8] if side == "A" else C.cpu()[:8, 0]
    blocks = [round(math.log2(v / 16), 2) if v > 0 else None for v in got.tolist()]
    want = [c // 2 for c in range(8)]
    ok = blocks == [float(w) for w in want]
    print(f"{'PASS' if ok else 'FAIL'} fp8 chunk probe ({side}): k chunk c=0..7 got scale block {blocks}; want {want}")
    return ok


def no_subnormals(x8):
    """Zero the e4m3 subnormals (|x| < 2**-6) so a test does not depend on how the matrix core treats them."""
    v = x8.float()
    return torch.where(v.abs() < 2.0 ** -6, 0.0, v).to(x8.dtype)


def fp8_subnormal_probe(dev):
    """Informational: does the scaled MFMA keep e4m3 subnormals? A[r, 0] = (r + 1) * 2**-9 (subnormal), B = 1."""
    A = torch.zeros(16, 128)
    A[:7, 0] = torch.arange(1, 8) * 2.0 ** -9
    B = torch.ones(16, 128)
    unit = torch.full((64,), 127, dtype=torch.int32, device=dev)
    C = torch.zeros(16, 16, device=dev)
    build_scaled(FMT_FP8_E4M3)(A.to(torch.float8_e4m3fn).view(torch.uint8).to(dev),
                               B.to(torch.float8_e4m3fn).view(torch.uint8).to(dev), unit, unit, C)
    torch.cuda.synchronize()
    got = C.cpu()[:7, 0] / 2.0 ** -9
    print(f"INFO fp8 e4m3 subnormals (units of 2**-9): got {got.tolist()}, exact [1..7] "
          f"({'kept' if torch.equal(got, torch.arange(1, 8).float()) else 'not kept exactly'})")


def check_dot(name, got, a, b, rel=1e-3):
    """Check got = a @ b.T for real-valued [16, K] operands (scales already applied). The reference is float64 and
    the bound is relative to the magnitude of the terms, |a| @ |b|.T: fp32 accumulation in a different order than
    the reference is off by a few ulp of the largest partial sums, which a fixed atol or an rtol on the (possibly
    cancelling) result does not allow for. A wrong lane or scale mapping is off by whole terms, i.e. far above
    rel * magnitude."""
    a, b = a.double(), b.double()
    ref, mag = a @ b.T, a.abs() @ b.abs().T
    err = (got.double() - ref).abs()
    ratio = err / (mag + 1e-30)
    worst = ratio.max().item()
    m, n = divmod(int(err.argmax()), err.shape[1])
    ok = bool((err <= rel * mag + 1e-6).all())
    print(f"{'PASS' if ok else 'FAIL'} {name}: max abs err {err.max().item():.3e} at C[{m},{n}] (|C| there "
          f"{ref[m, n].abs().item():.3e}, |A| @ |B|.T there {mag[m, n].item():.3e}), max |C| {ref.abs().max().item():.3e},"
          f" max err / (|A| @ |B|.T) {worst:.2e} (bound {rel:g})")
    return ok


def check(name, got, want, atol, rtol):
    ok = torch.allclose(got, want, atol=atol, rtol=rtol)
    err = (got - want).abs().max().item()
    print(f"{'PASS' if ok else 'FAIL'} {name}: max abs err {err:.3e}")
    return ok


def compile_smoke():
    """Trace and compile every kernel for the target arch without launching (FLYDSL_COMPILE_ONLY=1)."""
    z8 = torch.zeros(16, 128, dtype=torch.uint8)
    s = torch.zeros(64, dtype=torch.int32)
    C = torch.zeros(16, 16)
    build_addr_probe()(torch.zeros(16, 32, dtype=torch.int32), torch.zeros(64, 4, dtype=torch.int32))
    build_bf16()(torch.zeros(16, 32, dtype=torch.bfloat16), torch.zeros(16, 32, dtype=torch.bfloat16), C)
    build_scaled(FMT_FP8_E4M3)(z8, z8, s, s, C)
    build_scaled(FMT_FP4_E2M1)(z8[:, :64].contiguous(), z8[:, :64].contiguous(), s, s, C)


def main():
    dev = "cuda"
    gen = torch.Generator().manual_seed(0)
    ok = addr_probe(dev)

    A = torch.randn(16, 32, generator=gen).to(torch.bfloat16)
    B = torch.randn(16, 32, generator=gen).to(torch.bfloat16)
    C = torch.zeros(16, 16, device=dev)
    build_bf16()(A.to(dev), B.to(dev), C)
    torch.cuda.synchronize()
    bf16_ok = check("bf16 16x16x32", C.cpu(), A.float() @ B.float().T, 1e-3, 1e-3)
    if not bf16_ok:
        mfma_onehot_diagnose(dev)
    ok &= bf16_ok

    a8 = no_subnormals((torch.randn(16, 128, generator=gen) * 2).to(torch.float8_e4m3fn))
    b8 = no_subnormals((torch.randn(16, 128, generator=gen) * 2).to(torch.float8_e4m3fn))
    ea, sa = e8m0_random(16, 4, gen)
    eb, sb = e8m0_random(16, 4, gen)
    C.zero_()
    build_scaled(FMT_FP8_E4M3)(a8.view(torch.uint8).to(dev), b8.view(torch.uint8).to(dev),
                               scales_per_lane(ea).to(dev), scales_per_lane(eb).to(dev), C)
    torch.cuda.synchronize()
    fp8_ok = check_dot("scaled fp8 e4m3 16x16x128", C.cpu(), a8.float() * sa.repeat_interleave(32, 1),
                       b8.float() * sb.repeat_interleave(32, 1))
    if not fp8_ok:
        unit = torch.full((64,), 127, dtype=torch.int32, device=dev)
        C.zero_()
        build_scaled(FMT_FP8_E4M3)(a8.view(torch.uint8).to(dev), b8.view(torch.uint8).to(dev), unit, unit, C)
        torch.cuda.synchronize()
        unit_ok = check_dot("  diagnose: same fp8 operands, all scales 1.0", C.cpu(), a8.float(), b8.float())
        print("  -> scales or the k order within a lane are wrong (a k permutation shared by A and B is invisible"
              " with unit scales)" if unit_ok else
              "  -> wrong even with unit scales: operand or accumulator layout (see the bf16 one-hot probe)")
    ok &= fp8_ok
    ok &= fp8_chunk_diagnose(dev, "A")
    ok &= fp8_chunk_diagnose(dev, "B")
    fp8_subnormal_probe(dev)

    ca, va = fp4_random(16, 128, gen)
    cb, vb = fp4_random(16, 128, gen)
    C.zero_()
    build_scaled(FMT_FP4_E2M1)(fp4_pack(ca).to(dev), fp4_pack(cb).to(dev),
                               scales_per_lane(ea).to(dev), scales_per_lane(eb).to(dev), C)
    torch.cuda.synchronize()
    ok &= check_dot("scaled fp4 e2m1 16x16x128", C.cpu(), va * sa.repeat_interleave(32, 1),
                    vb * sb.repeat_interleave(32, 1))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
