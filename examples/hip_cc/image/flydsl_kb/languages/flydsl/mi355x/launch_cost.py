"""Measure the host cost of launching a FlyDSL kernel on this machine, and the ways to cut it.

    python3 launch_cost.py             # prints a table in microseconds per launch; exits 0

Kernels are trivial (one wave writes one value), so every number is launch overhead, not GPU work:

    jit call          calling a @flyc.jit function each time: signature binding, cache-key build and lookup,
                      argument packing, then the launch
    compiled call     flyc.compile(fn, *args) once, then call the returned CompiledFunction: argument
                      packing and the launch only (positional args; constexprs are baked in)
    jit, 4 kernels    one @flyc.jit function that launches 4 kernels: one host entry, 4 launches
    graph replay      the 4-kernel call captured once in a torch.cuda.CUDAGraph and replayed

Host time is wall time over many back-to-back calls with one synchronize at the end, so it is the rate the
host can issue launches; when that rate is slower than the kernels run, the GPU idles between kernels.
"""

import time

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import gpu

from mfma_layouts import elem_view


@flyc.kernel
def touch(X: fx.Tensor):
    Xv = elem_view(X)
    st = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
    reg = fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Float32)
    fx.memref_store_vec(fx.typing.Vector.from_elements([fx.Float32(1.0)], fx.Float32), reg)
    fx.copy(st, reg, fx.slice(Xv, (None, fx.Int32(fx.Index(gpu.thread_idx.x)))))


@flyc.jit
def one(X: fx.Tensor, stream: fx.Stream = fx.Stream(None)):
    touch(X).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)


@flyc.jit
def four(X: fx.Tensor, stream: fx.Stream = fx.Stream(None)):
    for _ in fx.range_constexpr(4):
        touch(X).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)


def per_call_us(fn, n=2000):
    for _ in range(50):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / n * 1e6


def compile_smoke():
    X = torch.zeros(64)
    one(X)
    four(X)


def main():
    X = torch.zeros(64, device="cuda")
    s = torch.cuda.current_stream()
    rows = [("jit call, 1 kernel", per_call_us(lambda: one(X, stream=s)), 1)]
    c1 = flyc.compile(one, X, s)
    rows.append(("compiled call, 1 kernel", per_call_us(lambda: c1(X, s)), 1))
    rows.append(("jit call, 4 kernels", per_call_us(lambda: four(X, stream=s)), 4))
    c4 = flyc.compile(four, X, s)
    rows.append(("compiled call, 4 kernels", per_call_us(lambda: c4(X, s)), 4))
    graph_row = None
    try:
        g = torch.cuda.CUDAGraph()
        side = torch.cuda.Stream()
        with torch.cuda.stream(side):
            c4(X, side)
            torch.cuda.synchronize()
            with torch.cuda.graph(g, stream=side):
                c4(X, side)
        graph_row = ("graph replay, 4 kernels", per_call_us(g.replay), 4)
    except Exception as exc:  # noqa: BLE001
        print(f"(graph capture not available here: {str(exc)[:200]})")
    if graph_row:
        rows.append(graph_row)
    print(f"{'path':28s} {'us per call':>12s} {'us per kernel':>14s}")
    for name, us, k in rows:
        print(f"{name:28s} {us:12.1f} {us / k:14.1f}")


if __name__ == "__main__":
    main()
