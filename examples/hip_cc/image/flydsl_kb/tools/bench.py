#!/usr/bin/env python3
"""Time a candidate against a reference on the GPU, per input case, and check that they agree.

Two ways to name what to time:

  python3 bench.py --model model.py --cand solution/kernel.py
      KernelBench-style reference: model.py defines Model, get_inputs() and get_init_inputs(). The reference
      is Model(*get_init_inputs())(*inputs); the candidate is the same model called with fn=<cand>.module_fn
      when forward() takes fn, else <cand>.module_fn(*inputs). Use --entry to name another function.

  python3 bench.py --ref ref.py:fn --cand mine.py:fn --inputs cases.py:make_inputs
      Any two callables. make_inputs() returns one argument list, or a list of argument lists (one per case).

Method (per case): check outputs with torch.testing.assert_close (--atol/--rtol), then time in rounds of
B C C B (B = reference, C = candidate) so drift hits both sides equally. Each sample flushes L2 by writing a
256 MiB buffer, then times one call between CUDA events. Reports the median per side and
speedup = median(B) / median(C); with several cases, also the geomean speedup.
--graph captures each side in a CUDA graph first and times replays (removes host launch cost, which shows
how much of a small kernel's time is launch overhead).

On the eval machines, run it with the GPU tool from your workspace, for example:
    cp /kb/tools/bench.py scratch/ && aka-eval run -f scratch -- python3 scratch/bench.py --model model.py \\
        --cand solution/kernel.py
"""

import argparse
import importlib.util
import inspect
import math
import statistics
import sys
from pathlib import Path

import torch


def load(path):
    path = Path(path).resolve()
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(path.stem.replace("-", "_"), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def attr(spec):
    file, _, name = spec.partition(":")
    return getattr(load(file), name)


def to_cuda(xs):
    return [x.cuda() if isinstance(x, torch.Tensor) else x for x in xs]


def cases_from(model_file, cand_file, entry):
    ref_mod, cand_mod = load(model_file), load(cand_file)
    torch.manual_seed(0)
    model = ref_mod.Model(*(ref_mod.get_init_inputs() or [])).cuda().eval()
    cand_fn = getattr(cand_mod, entry)
    has_fn = "fn" in inspect.signature(model.forward).parameters
    inputs = to_cuda(ref_mod.get_inputs())

    def ref(*x):
        return model(*x)

    def cand(*x):
        return model(*x, fn=cand_fn) if has_fn else cand_fn(*x)

    return ref, cand, [inputs]


def compare(a, b, atol, rtol):
    if isinstance(a, torch.Tensor):
        torch.testing.assert_close(b, a, atol=atol, rtol=rtol)
    elif isinstance(a, (list, tuple)):
        for x, y in zip(a, b, strict=True):
            compare(x, y, atol, rtol)


def sampler(fn, args, use_graph):
    if not use_graph:
        return lambda: fn(*args)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            fn(*args)
    torch.cuda.current_stream().wait_stream(side)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn(*args)
    return g.replay


def time_once(call, flush):
    flush.zero_()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    call()
    end.record()
    end.synchronize()
    return start.elapsed_time(end)


def bench_case(ref, cand, args, a):
    with torch.no_grad():
        compare(ref(*args), cand(*args), a.atol, a.rtol)
        calls = {"B": sampler(ref, args, a.graph), "C": sampler(cand, args, a.graph)}
        flush = torch.empty(256 * 1024 * 1024 // 4, device="cuda")
        for _ in range(a.warmup):
            calls["B"]()
            calls["C"]()
        times = {"B": [], "C": []}
        for _ in range(a.rounds):
            for side in "BCCB":
                times[side] += [time_once(calls[side], flush) for _ in range(a.iters)]
    return statistics.median(times["B"]), statistics.median(times["C"])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", help="KernelBench-style reference file (Model, get_inputs, get_init_inputs)")
    p.add_argument("--ref", help="reference callable, file.py:name")
    p.add_argument("--cand", required=True, help="candidate file (with --model) or file.py:name")
    p.add_argument("--inputs", help="file.py:name returning one argument list or a list of them")
    p.add_argument("--entry", default="module_fn", help="candidate function name with --model")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iters", type=int, default=25, help="samples per side per B/C slot")
    p.add_argument("--rounds", type=int, default=2, help="B C C B rounds")
    p.add_argument("--atol", type=float, default=1e-2)
    p.add_argument("--rtol", type=float, default=1e-2)
    p.add_argument("--graph", action="store_true", help="time CUDA-graph replays instead of direct calls")
    a = p.parse_args()

    if a.model:
        ref, cand, cases = cases_from(a.model, a.cand, a.entry)
    else:
        if not (a.ref and a.inputs):
            p.error("give --model, or --ref with --inputs")
        ref, cand = attr(a.ref), attr(a.cand)
        made = attr(a.inputs)()
        is_list = isinstance(made, (list, tuple)) and made and all(isinstance(c, (list, tuple)) for c in made)
        cases = [to_cuda(c) for c in made] if is_list else [to_cuda(made)]

    speedups = []
    for i, args in enumerate(cases):
        try:
            b, c = bench_case(ref, cand, args, a)
        except AssertionError as exc:
            print(f"case {i}: MISMATCH\n{str(exc)[:1500]}")
            sys.exit(1)
        speedups.append(b / c)
        print(f"case {i}: reference {b * 1e3:9.2f} us  candidate {c * 1e3:9.2f} us  speedup {b / c:6.3f}x")
    if len(speedups) > 1:
        print(f"geomean speedup {math.exp(sum(map(math.log, speedups)) / len(speedups)):.3f}x")


if __name__ == "__main__":
    main()
