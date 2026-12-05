"""Training schedules shared by the rollout hooks (flydsl-rl-from-base-plan.md B.4, B.6).

* Clock ratchet: the episode wall clock starts at CC_CLOCK_T0 (3,600 s) and moves toward CC_CLOCK_TMIN (1,800 s)
  by CC_CLOCK_RATE (0.5%) per training step, only while the gate is open, and never moves back up. The gate opens at
  a validation evaluation whose mean r_task is at least CC_CLOCK_GATE (0.97) times the best validation mean within
  the trailing CC_CLOCK_WINDOW (20) steps, and closes at one below it; with no evaluation yet it is closed. A step
  whose clock-stop rate is above CC_CLOCK_STOP_RATIO (1.5) times the first step's also holds the clock.
* Call-bonus weight: lambda(k) rises linearly from 0 at step 0 to CC_BONUS_LAMBDA (0.05) at step CC_BONUS_STEPS (50).
* Concurrency: ``ConcurrencyGate`` caps in-flight episodes; it starts at CC_CONC_START (96) and lowers the cap by
  CC_CONC_STEP (8), never below CC_CONC_FLOOR (64), when the grader utilization averaged over CC_CONC_WINDOW_S (1 h)
  exceeds CC_CONC_HIGH (0.75); it raises it again below CC_CONC_LOW (0.6), at most back to the start.

The state is one JSON file (CC_SCHEDULE_FILE, next to the checkpoints) so it survives resubmits. Each update is
keyed by step, so replaying a step after a restart changes nothing.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from collections import deque
from pathlib import Path

logger = logging.getLogger("hip_cc_schedule")


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


class Schedule:
    def __init__(self, path: str | None, *, t0: float | None = None, t_min: float | None = None,
                 rate: float | None = None, gate: float | None = None, window: int | None = None,
                 stop_ratio: float | None = None, lam: float | None = None, lam_steps: int | None = None):
        self.path = Path(path) if path else None
        self.t0 = t0 if t0 is not None else _f("CC_CLOCK_T0", 3600)
        self.t_min = t_min if t_min is not None else _f("CC_CLOCK_TMIN", 1800)
        self.rate = rate if rate is not None else _f("CC_CLOCK_RATE", 0.005)
        self.gate = gate if gate is not None else _f("CC_CLOCK_GATE", 0.97)
        self.window = window if window is not None else int(_f("CC_CLOCK_WINDOW", 20))
        self.stop_ratio = stop_ratio if stop_ratio is not None else _f("CC_CLOCK_STOP_RATIO", 1.5)
        self.lam_max = lam if lam is not None else _f("CC_BONUS_LAMBDA", 0.05)
        self.lam_steps = lam_steps if lam_steps is not None else int(_f("CC_BONUS_STEPS", 50))
        self.state = {"step": -1, "clock_s": self.t0, "gate_open": False, "val": [], "stop_rate0": None,
                      "history": []}
        self._mtime = None
        self.load()

    def load(self) -> None:
        if self.path is None or not self.path.exists():
            return
        mtime = self.path.stat().st_mtime
        if mtime == self._mtime:
            return
        try:
            self.state.update(json.loads(self.path.read_text()))
            self._mtime = mtime
        except ValueError:
            logger.warning("schedule file %s unreadable; keeping the state in memory", self.path)

    def save(self) -> None:
        if self.path is None:
            return
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=1))
        os.replace(tmp, self.path)
        self._mtime = self.path.stat().st_mtime

    def clock_s(self) -> float:
        self.load()
        return float(self.state["clock_s"])

    def lam(self, step: int | None = None) -> float:
        self.load()
        k = self.state["step"] + 1 if step is None else step
        if self.lam_steps <= 0:
            return self.lam_max
        return self.lam_max * min(1.0, max(0, k) / self.lam_steps)

    def on_eval(self, step: int, val_mean: float | None) -> None:
        """A validation-split evaluation at ``step``: record it and set the gate."""
        self.load()
        if val_mean is None or any(s == step for s, _ in self.state["val"]):
            return
        self.state["val"].append([step, float(val_mean)])
        recent = [m for s, m in self.state["val"] if s >= step - self.window]
        self.state["gate_open"] = val_mean >= self.gate * max(recent)
        logger.info("schedule: eval %d val %.4f best %.4f gate %s", step, val_mean, max(recent),
                    self.state["gate_open"])
        self.save()

    def on_step(self, step: int, clock_stop_rate: float | None) -> float:
        """After training step ``step``: advance the clock if the gate is open. Returns the clock."""
        self.load()
        if step <= self.state["step"]:
            return float(self.state["clock_s"])
        if self.state["stop_rate0"] is None and clock_stop_rate is not None:
            self.state["stop_rate0"] = clock_stop_rate
        base = self.state["stop_rate0"]
        stop_ok = clock_stop_rate is None or base is None or clock_stop_rate <= self.stop_ratio * max(base, 0.02)
        moved = False
        if self.state["gate_open"] and stop_ok and self.state["clock_s"] > self.t_min:
            self.state["clock_s"] = max(self.t_min, self.state["clock_s"] * (1 - self.rate))
            moved = True
        self.state["step"] = step
        self.state["history"].append([step, round(self.state["clock_s"], 1), moved, clock_stop_rate])
        self.state["history"] = self.state["history"][-500:]
        self.save()
        return float(self.state["clock_s"])


def pool_utilization(body: dict) -> tuple[int | None, float | None]:
    """(healthy GPUs, busy fraction) from a grader /health reply: the aka_flydsl route's executor list, or the
    relay's top-level counts."""
    executors = body.get("executors")
    if isinstance(executors, list) and executors:
        workers = sum(int(e.get("workers") or 0) for e in executors)
        healthy = sum(int(e.get("healthy") or 0) for e in executors)
        idle = [e.get("idle") for e in executors if isinstance(e.get("idle"), (int, float))]
        busy = (1.0 - sum(idle) / workers) if workers and len(idle) == len(executors) else None
        return healthy, busy
    healthy = body.get("healthy")
    workers, idle = body.get("workers"), body.get("idle")
    busy = (1.0 - idle / workers) if isinstance(workers, (int, float)) and workers and \
        isinstance(idle, (int, float)) else None
    return (int(healthy) if isinstance(healthy, (int, float)) else None), busy


class ConcurrencyGate:
    def __init__(self, start: int | None = None, floor: int | None = None, step: int | None = None,
                 high: float | None = None, low: float | None = None, window_s: float | None = None,
                 hold_s: float | None = None, clock=time.monotonic, log_path: str | None = None):
        self.start = int(start if start is not None else _f("CC_CONC_START", 96))
        self.floor = int(floor if floor is not None else _f("CC_CONC_FLOOR", 64))
        self.step = int(step if step is not None else _f("CC_CONC_STEP", 8))
        self.high = high if high is not None else _f("CC_CONC_HIGH", 0.75)
        self.low = low if low is not None else _f("CC_CONC_LOW", 0.6)
        self.window_s = window_s if window_s is not None else _f("CC_CONC_WINDOW_S", 3600)
        # After a change, wait this long (and for a fresh window) before the next one.
        self.hold_s = hold_s if hold_s is not None else _f("CC_CONC_HOLD_S", 1800)
        self.clock = clock
        self.limit = self.start
        self.samples: deque[tuple[float, float]] = deque()
        self.changed_at = clock()
        self.active = 0
        self.log_path = log_path or os.environ.get("CC_CONC_LOG")
        self._cond = asyncio.Condition()

    def utilization(self) -> float | None:
        now = self.clock()
        while self.samples and self.samples[0][0] < now - self.window_s:
            self.samples.popleft()
        return sum(b for _, b in self.samples) / len(self.samples) if self.samples else None

    def observe(self, busy: float | None) -> None:
        if busy is None:
            return
        now = self.clock()
        self.samples.append((now, float(busy)))
        util = self.utilization()
        covered = self.samples[0][0] <= now - 0.5 * self.window_s
        if util is None or not covered or now - self.changed_at < self.hold_s:
            return
        new = self.limit
        if util > self.high and self.limit > self.floor:
            new = max(self.floor, self.limit - self.step)
        elif util < self.low and self.limit < self.start:
            new = min(self.start, self.limit + self.step)
        if new != self.limit:
            logger.warning("concurrency %d -> %d (grader utilization %.2f over %.0f s)", self.limit, new, util,
                           self.window_s)
            self._record({"t": round(time.time(), 1), "from": self.limit, "to": new, "util": round(util, 3)})
            self.limit, self.changed_at = new, now
            self.samples.clear()
            self._wake()

    def _record(self, record: dict) -> None:
        if self.log_path:
            with open(self.log_path, "a") as f:
                f.write(json.dumps(record) + "\n")

    def _wake(self) -> None:
        async def notify():
            async with self._cond:
                self._cond.notify_all()
        try:
            asyncio.get_running_loop().create_task(notify())
        except RuntimeError:
            pass

    async def acquire(self) -> None:
        async with self._cond:
            await self._cond.wait_for(lambda: self.active < self.limit)
            self.active += 1

    async def release(self) -> None:
        async with self._cond:
            self.active = max(0, self.active - 1)
            self._cond.notify_all()
