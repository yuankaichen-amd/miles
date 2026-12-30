"""Per-rank trainer phase timing and a windowed torch-profiler trace, both off unless MILES_PROF_DIR is set.

MILES_PROF_DIR       directory for phases.<host>.r<rank>.jsonl (one line per phase per rank) and traces.
MILES_PROF_TRACE     comma-separated "<phase>:<first microbatch>:<count>", e.g. "train:20:4,logprob:20:4": trace
                     forward calls [20, 24) of that phase (with the backward passes the schedule interleaves) on
                     MILES_PROF_TRACE_RANKS. Phases: train, logprob.
MILES_PROF_TRACE_RANKS  comma-separated global ranks to trace (default "0").
MILES_PROF_TRACE_STEP   rollout id whose phase gets traced (default 1, so step 0 warms up the kernels).

Phases synchronize the device at both ends, so their times are device-complete per rank; the sync costs a few ms per
phase, not per microbatch.
"""

import functools
import json
import os
import socket
import time
from contextlib import contextmanager

import torch

_DIR = os.environ.get("MILES_PROF_DIR")
_state = {"rollout_id": -1, "peak": 0}
_stack: list[int] = []


def enabled() -> bool:
    return bool(_DIR)


def set_rollout_id(rollout_id: int) -> None:
    _state["rollout_id"] = rollout_id


def _rank() -> int:
    return torch.distributed.get_rank() if torch.distributed.is_initialized() else 0


def _write(record: dict) -> None:
    os.makedirs(_DIR, exist_ok=True)
    path = os.path.join(_DIR, f"phases.{socket.gethostname()}.r{_rank()}.jsonl")
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


@contextmanager
def phase(name: str, **extra):
    if not _DIR:
        yield
        return
    torch.cuda.synchronize()
    alloc0 = torch.cuda.memory_allocated()
    # Each phase resets the allocator peak so phase_peak_gb covers this phase alone; a nested phase hands its peak
    # up the stack so the enclosing phase still sees it. mem_gb stays the cumulative peak since process start.
    _stack.append(0)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    try:
        yield
    finally:
        torch.cuda.synchronize()
        t1 = time.time()
        phase_peak = max(torch.cuda.max_memory_allocated(), _stack.pop())
        if _stack:
            _stack[-1] = max(_stack[-1], phase_peak)
        _state["peak"] = max(_state["peak"], phase_peak)
        _write(
            dict(
                rollout=_state["rollout_id"],
                phase=name,
                rank=_rank(),
                host=socket.gethostname(),
                start=t0,
                sec=t1 - t0,
                mem_gb=_state["peak"] / 2**30,
                reserved_gb=torch.cuda.max_memory_reserved() / 2**30,
                alloc_start_gb=alloc0 / 2**30,
                alloc_end_gb=torch.cuda.memory_allocated() / 2**30,
                phase_peak_gb=phase_peak / 2**30,
                **extra,
            )
        )


def _trace_window(phase_name: str):
    """(first, count) of the traced forward calls of ``phase_name`` on this rank and step, or None."""
    spec = os.environ.get("MILES_PROF_TRACE")
    if not (_DIR and spec):
        return None
    ranks = {int(r) for r in os.environ.get("MILES_PROF_TRACE_RANKS", "0").split(",")}
    if _rank() not in ranks:
        return None
    if _state["rollout_id"] != int(os.environ.get("MILES_PROF_TRACE_STEP", "1")):
        return None
    for item in spec.split(","):
        name, first, count = item.split(":")
        if name == phase_name:
            return int(first), int(count)
    return None


def wrap_forward_step(fn, phase_name: str):
    """Count forward calls of one phase and run the torch profiler over the configured window of them."""
    window = _trace_window(phase_name)
    if window is None:
        return fn
    first, count = window
    calls = {"n": 0, "prof": None}

    def _stop():
        prof = calls["prof"]
        if prof is None:
            return
        torch.cuda.synchronize()
        prof.stop()
        path = os.path.join(
            _DIR, f"trace.{phase_name}.{socket.gethostname()}.r{_rank()}.mb{first}-{first + count}.json.gz"
        )
        prof.export_chrome_trace(path)
        calls["prof"] = None

    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        n = calls["n"]
        if n == first:
            torch.cuda.synchronize()
            calls["prof"] = torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                record_shapes=True,
                with_stack=False,
            )
            calls["prof"].start()
        elif n == first + count:
            _stop()
        calls["n"] = n + 1
        return fn(*args, **kwargs)

    wrapped.stop_trace = _stop
    return wrapped
