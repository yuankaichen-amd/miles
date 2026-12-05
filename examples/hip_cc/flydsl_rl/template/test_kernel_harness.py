#!/usr/bin/env python3
"""Correctness / performance harness for a torch2flydsl training task built from a PyTorch ``module_fn`` reference.

``model.py`` defines ``module_fn``, a ``Model`` whose ``forward(*inputs, fn=module_fn)`` holds the parameters and
passes them to ``fn``, and ``get_inputs()`` / ``get_init_inputs()``. The candidate exposes ``flydsl_module_fn`` with
the same signature. Each case seeds the RNG, builds ``Model(*get_init_inputs())`` and ``get_inputs()`` on the GPU,
and compares ``model(*inputs, fn=flydsl_module_fn)`` against ``model(*inputs)``, so both use the same parameters.
A case may override module-level shape constants of ``model.py``; the candidate must not depend on the defaults.

The baseline role times ``model(*inputs)`` (PyTorch eager); the candidate role times the same call with
``fn=flydsl_module_fn``. Timing uses the canonical graph-or-events benchmark with replay validation.
"""
import argparse
import importlib.util
import inspect
import math
import os
import random
import re
import sys
import time
import types
from pathlib import Path

from _aka_benchmark import TimedRun, benchmark_cuda_graph_or_events
from scripts.replay_checks import require_unchanged, verify_timed_run

from task_runtime import candidate_relative_path
KERNEL_FILE = candidate_relative_path()
ARENA_PROVIDED_BASELINE = False
MODEL_FILE = "model.py"
KERNEL_ENTRY = "flydsl_module_fn"

SHAPES = __SHAPES__
ATOL = __ATOL__
RTOL = __RTOL__


def _resolve_kernel_dir():
    return str(Path(__file__).resolve().parent)


_KERNEL_DIR = _resolve_kernel_dir()


def _load_module(kernel_dir, filename, alias):
    if filename == KERNEL_FILE and ARENA_PROVIDED_BASELINE:
        return None
    entry = os.path.join(kernel_dir, filename)
    if not os.path.isfile(entry):
        return None
    if kernel_dir not in sys.path:
        sys.path.insert(0, kernel_dir)
    spec = importlib.util.spec_from_file_location(alias, entry)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    if filename == KERNEL_FILE:
        _require_candidate_outputs(mod)
    return mod


def _model_module(overrides, alias):
    path = Path(_KERNEL_DIR) / MODEL_FILE
    src = path.read_text()
    for name, value in sorted(overrides.items()):
        src, n = re.subn(rf"^{re.escape(name)}\s*=\s*[^\n]+", f"{name} = {value!r}", src, flags=re.M)
        if n != 1:
            raise AssertionError(f"model.py has no single module constant {name}")
    mod = types.ModuleType(alias)
    mod.__file__ = str(path)
    exec(compile(src, str(path), "exec"), mod.__dict__)
    return mod


def _seed(seed):
    import torch

    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except Exception:  # noqa: BLE001
        pass


def _build(shape):
    import torch

    mmod = _model_module(shape["overrides"], "torch_model")
    _seed(shape["seed"])
    init = list(mmod.get_init_inputs() or [])
    model = mmod.Model(*init)
    inputs = list(mmod.get_inputs())
    model = model.to("cuda").eval()
    inputs = [x.to("cuda") if isinstance(x, torch.Tensor) else x for x in inputs]
    if "fn" not in inspect.signature(model.forward).parameters:
        raise AssertionError("Model.forward takes no fn; the task cannot bind a candidate")
    return model, inputs


def _clone(inputs):
    import torch

    return [x.clone() if isinstance(x, torch.Tensor) else x for x in inputs]


def _tensors_of(inputs):
    import torch

    return tuple(x for x in inputs if isinstance(x, torch.Tensor))


def _compare(actual, expected):
    import torch

    if isinstance(expected, (list, tuple)):
        if not isinstance(actual, (list, tuple)) or len(actual) != len(expected):
            return False, "output structure differs from the reference"
        for a, e in zip(actual, expected):
            ok, msg = _compare(a, e)
            if not ok:
                return False, msg
        return True, ""
    if isinstance(expected, torch.Tensor):
        if not isinstance(actual, torch.Tensor):
            return False, "output is not a tensor"
        if actual.shape != expected.shape or actual.dtype != expected.dtype:
            return False, f"output {tuple(actual.shape)} {actual.dtype} != {tuple(expected.shape)} {expected.dtype}"
        if expected.is_floating_point() and not bool(torch.isfinite(actual).all()):
            return False, "non-finite output"
        try:
            torch.testing.assert_close(actual, expected, atol=ATOL, rtol=RTOL, equal_nan=False)
        except AssertionError as exc:
            return False, str(exc)[:2000]
        return True, ""
    return (actual == expected), "" if actual == expected else "scalar output mismatch"


def _finite(out):
    import torch

    if isinstance(out, (list, tuple)):
        return all(_finite(o) for o in out)
    return not isinstance(out, torch.Tensor) or not out.is_floating_point() or bool(torch.isfinite(out).all())


def _retry(fn, tries=4, what="op"):
    import torch

    last = None
    for i in range(tries):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - transient HIP OOM on a shared GPU
            if "out of memory" in str(exc).lower():
                last = exc
                torch.cuda.empty_cache()
                time.sleep(2.0 * (i + 1))
                continue
            raise
    raise RuntimeError(f"{what} failed after {tries} retries: {last}")


def _name(shape):
    return shape["name"]


def run_correctness(verbose=True):
    import torch

    kmod = _load_module(_KERNEL_DIR, KERNEL_FILE, "flydsl_kernel")
    has_kernel = kmod is not None and hasattr(kmod, KERNEL_ENTRY)
    if not ARENA_PROVIDED_BASELINE and not has_kernel:
        raise RuntimeError(f"kernel.py does not define {KERNEL_ENTRY}")
    failures = []
    for shape in SHAPES:
        model, inputs = _build(shape)
        with torch.no_grad():
            ref_in = _clone(inputs)
            ref = model(*ref_in)
            again = model(*_clone(inputs))
        torch.cuda.synchronize()
        if not _finite(ref):
            raise AssertionError(f"reference output is not finite on {_name(shape)}")
        ok, msg = _compare(again, ref)
        if not ok:
            raise AssertionError(f"reference is not reproducible on {_name(shape)}: {msg}")
        ref_keeps_inputs = True
        try:
            require_unchanged(_tensors_of(ref_in), _tensors_of(inputs))
        except AssertionError:
            ref_keeps_inputs = False
        if has_kernel and not ARENA_PROVIDED_BASELINE:
            cand_in = _clone(inputs)
            with torch.no_grad():
                out = _retry(lambda: model(*cand_in, fn=kmod.flydsl_module_fn), what=KERNEL_ENTRY)
            torch.cuda.synchronize()
            if ref_keeps_inputs:
                require_unchanged(_tensors_of(cand_in), _tensors_of(inputs))
            ok, msg = _compare(out, ref)
            if verbose:
                print(f"  {'PASS' if ok else 'FAIL'}: {_name(shape)} {msg[:400]}")
            if not ok:
                failures.append(_name(shape))
        elif verbose:
            print(f"  PASS: {_name(shape)} reference finite and reproducible")
        del model, inputs
        torch.cuda.empty_cache()
    print(f"correctness: {'pass' if not failures else 'fail'}")
    assert not failures, f"correctness FAILED for: {failures}"
    return True


def _replay_validator(model, inputs):
    """Replay validation when the operator returns one tensor and has a floating input to perturb."""
    import torch

    tensors = _tensors_of(inputs)
    floats = [x for x in tensors if x.dtype in (torch.float32, torch.float16, torch.bfloat16)]
    if not floats:
        return None
    originals = tuple(x.clone() for x in tensors)
    with torch.no_grad():
        expected = model(*inputs)
    if not isinstance(expected, torch.Tensor):
        return None
    require_unchanged(tensors, originals)

    def validate(timed):
        with torch.no_grad():
            return verify_timed_run(
                timed, inputs=tensors, originals=originals, expected=expected,
                perturb=lambda: floats[0].mul_(0.5), reference=lambda: model(*inputs),
                compare=lambda actual, ref: _assert(_compare(actual, ref)),
            )
    return validate


def _assert(result):
    ok, msg = result
    if not ok:
        raise AssertionError(f"Numerical mismatch in timed run: {msg[:400]}")


def _mean_ms(fn, warmup, iters, validate=None):
    timed = TimedRun() if validate is not None else None
    mean_ms, meta = benchmark_cuda_graph_or_events(fn, warmup=warmup, repetition=iters, timed_run=timed)
    if validate is not None:
        meta.update(validate(timed))
    return mean_ms, meta


def arena_benchmark(warmup=10, iters=100, verbose=True):
    import torch

    kmod = _load_module(_KERNEL_DIR, KERNEL_FILE, "flydsl_kernel")
    use_kernel = not ARENA_PROVIDED_BASELINE
    if use_kernel and (kmod is None or not hasattr(kmod, KERNEL_ENTRY)):
        raise RuntimeError(f"kernel.py does not define {KERNEL_ENTRY}")
    report = []
    perf = [s for s in SHAPES if s["perf"]]
    for idx, shape in enumerate(perf):
        model, inputs = _build(shape)
        with torch.no_grad():
            if use_kernel:
                fn = kmod.flydsl_module_fn
                validate = _replay_validator(model, inputs)
                ms, meta = _mean_ms(lambda: model(*inputs, fn=fn), warmup, iters, validate=validate)
            else:
                ms, meta = _mean_ms(lambda: model(*inputs), warmup, iters)
        report.append({"test_case_id": f"test_case_{idx}", "execution_time_ms": ms, **meta,
                       "case_name": _name(shape)})
        if verbose:
            print(f"{_name(shape):<32} {ms:>10.4f} ms  {meta.get('benchmark_method')}")
        del model, inputs
        torch.cuda.empty_cache()
    if verbose and report:
        geo = math.exp(sum(math.log(r["execution_time_ms"]) for r in report) / len(report))
        print(f"Geometric mean latency: {geo:.4f} ms")
    return report


def _require_candidate_outputs(mod):
    import functools
    for name in tuple(vars(mod)):
        target = getattr(mod, name)
        if name.startswith("flydsl_") and callable(target):
            @functools.wraps(target)
            def checked(*args, __target=target, **kwargs):
                try:
                    result = __target(*args, **kwargs)
                except NotImplementedError as exc:
                    raise RuntimeError("Executed candidate is unimplemented; no baseline fallback") from exc
                if result is None:
                    raise RuntimeError("Candidate operator returned None; output is required")
                return result
            setattr(mod, name, checked)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="torch2flydsl module_fn harness")
    parser.add_argument("--correctness", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=100)
    args = parser.parse_args()
    if args.correctness:
        try:
            run_correctness()
        except AssertionError as exc:
            print(f"ASSERTION: {exc}")
            sys.exit(1)
        sys.exit(0)
    arena_benchmark(warmup=args.warmup, iters=args.iterations)
