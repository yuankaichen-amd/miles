"""Episode reward for the FlyDSL RL run (flydsl-rl-from-base-plan.md B.3, B.4).

    sigma(s) = clip((log s - log s0) / (log S_task - log s0), 0, 1)
    A tasks (from scratch):        r_task = 0.25*correct + 0.75*correct*sigma(s),  s0 = 0.1
    B tasks (from a working seed): r_task = correct*sigma(s),                      s0 = 1

s is the geomean speedup of the last kernel. Penalties: -0.2 for invalid output (a degenerate reply, a bundle over
4 MiB, an anti-cheat reject or a CUDA-graph capture failure) and -0.02 per full output-cap hit, at most -0.1. The
call bonus ``lam * (1 - min(calls, 200) / 200)`` is added per group (``add_call_bonus``) to the episodes whose
r_task is within ``gate`` of the group's best.
"""

from __future__ import annotations

import math

S0 = {"A": 0.1, "B": 1.0}
CORRECT_FLOOR = 0.25
INVALID_PENALTY = 0.2
CAP_HIT_PENALTY = 0.02
CAP_HIT_MAX = 0.1
BUNDLE_LIMIT = 4 * 1024 * 1024
CALL_CAP = 200
GRAPH_FAILURE_MARKERS = ("graph capture", "cudagraph", "hipgraph", "cuda graph", "stream capture")


def pipeline_of(label: dict) -> str:
    """'B' for tasks that start from a working seed (implemented), else 'A'."""
    value = str(label.get("pipeline") or "").upper()
    if value in S0:
        return value
    return "B" if label.get("implemented") else "A"


def sigma(speedup: float | None, s0: float, s_task: float) -> float:
    if not speedup or speedup <= 0 or s_task <= s0:
        return 0.0
    return min(1.0, max(0.0, (math.log(speedup) - math.log(s0)) / (math.log(s_task) - math.log(s0))))


def task_reward(correct: bool, speedup: float | None, pipeline: str, s_task: float) -> float:
    if not correct:
        return 0.0
    s = sigma(speedup, S0[pipeline], s_task)
    return CORRECT_FLOOR + (1 - CORRECT_FLOOR) * s if pipeline == "A" else s


def log_slope(correct: bool, speedup: float | None, pipeline: str, s_task: float) -> float:
    """d r_task / d log(speedup): how far grader timing noise moves this episode's reward."""
    s0 = S0[pipeline]
    if not correct or not speedup or s_task <= s0 or not 0 < sigma(speedup, s0, s_task) < 1:
        return 0.0
    weight = 1 - CORRECT_FLOOR if pipeline == "A" else 1.0
    return round(weight / (math.log(s_task) - math.log(s0)), 6)


def invalid_reasons(grade: dict, code: str, gateway: dict) -> list[str]:
    reasons = []
    if int(gateway.get("degenerate") or 0) > 0:
        reasons.append("degenerate")
    if len(code.encode()) > BUNDLE_LIMIT:
        reasons.append("bundle_size")
    if grade.get("audit") is False and grade.get("compiled") is not False:
        reasons.append("anti_cheat")
    text = " ".join(str(grade.get(k) or "") for k in ("error", "detail", "message", "log")).lower()
    if any(marker in text for marker in GRAPH_FAILURE_MARKERS):
        reasons.append("graph_capture")
    return reasons


def penalties(grade: dict, code: str, gateway: dict) -> tuple[float, list[str]]:
    reasons = invalid_reasons(grade, code, gateway)
    cap = min(CAP_HIT_MAX, CAP_HIT_PENALTY * int(gateway.get("cap_hits") or 0))
    return (INVALID_PENALTY if reasons else 0.0) + cap, reasons


def legacy_score(speedup: float | None) -> float:
    return max(0.0, 1.0 - 1.05 / speedup) if speedup else 0.0


def call_bonus(lam: float, calls: int | None) -> float:
    return lam * (1.0 - min(int(calls or 0), CALL_CAP) / CALL_CAP)


def add_call_bonus(entries: list[dict], lam: float, gate: float = 0.05) -> list[float]:
    """Rewards after the bonus; ``entries`` hold ``reward`` (r_task minus penalties), ``r_task`` and ``calls``."""
    if lam <= 0 or not entries:
        return [e["reward"] for e in entries]
    best = max(e["r_task"] for e in entries)
    return [e["reward"] + (call_bonus(lam, e["calls"]) if e["r_task"] >= best - gate and e["r_task"] > 0 else 0.0)
            for e in entries]
