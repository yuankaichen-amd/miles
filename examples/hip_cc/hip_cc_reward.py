"""Episode reward for the FlyDSL RL run (flydsl-rl-from-base-plan.md B.3, B.4).

    sigma(s) = clip((log s - log s0) / (log S_task - log s0), 0, 1)
    A tasks (from scratch):        r_task = 0.25*correct + 0.75*correct*sigma(s),  s0 = 0.1
    B tasks (from a working seed): r_task = correct*sigma(s),                      s0 = 1

s is the geomean speedup of the last kernel. Penalties: -0.2 for invalid output (a degenerate reply, a bundle over
4 MiB, an anti-cheat reject or a CUDA-graph capture failure) and -0.02 per full output-cap hit, at most -0.1. The
call bonus ``lam * (1 - min(calls, 200) / 200)`` is added per group (``add_call_bonus``) to the episodes whose
r_task is within ``gate`` of the group's best.

Hybrid reward (CC_REWARD=hybrid, flydsl-rl-from-base.plan.md E.3, decided Dec 30):

    r_task = 0.20*correct + 0.10*catch_up(s) + 0.70*max(0, P)    (uncapped: P past 1 keeps paying up to the L clip)
    catch_up(s) = clip(log(s / 0.1) / log(10), 0, 1)
    P = AKA v2.0.0 roofline progress over the grade's per-case times and the label's roofline (estimate E, bound L):
        room = log(max(1.3, b / E)); moved = sign(log s_c) * max(|log s_c| - log 1.02, 0)
        p_c = clip(moved / room, -1, max(1, log(b / L) / room)); P = mean of p_c

The rewarded kernel is whichever of the final and best checked kernels scores higher, times 0.5 when the final kernel
is wrong. A label with no usable roofline (``roofline`` missing or ``roofline_fallback`` set) keeps the log reward.
"""

from __future__ import annotations

import math
import statistics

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


HYBRID_WEIGHTS = (0.20, 0.10, 0.70)
WRONG_FINAL_FACTOR = 0.5
CATCH_UP_S0 = 0.1
# Per-case progress ceiling for training (Y-1 guard): keeps a few over-counted roofline estimates from dominating.
CASE_PROGRESS_CAP = 2.0
# AKA v2.0.0 src/score.py constants.
SPEEDUP_DEADBAND = 1.02
MIN_HEADROOM = 1.3


def usable_roofline(label: dict) -> dict | None:
    """The label's per-case roofline ``{case: {"estimate_us", "bound_us"}}``, or None when the task falls back."""
    roof = label.get("roofline")
    if not roof or label.get("roofline_fallback"):
        return None
    cases = roof.get("cases", roof)
    ok = all(isinstance(v, dict) and (v.get("estimate_us") or 0) > 0 and (v.get("bound_us") or 0) > 0
             for v in cases.values())
    return cases if cases and ok else None


def case_times(grade: dict) -> dict[str, tuple[float, float]]:
    """``{case: (baseline_ms, candidate_ms)}`` from a grade reply's per_case list."""
    out = {}
    for c in grade.get("per_case") or []:
        b, x = c.get("baseline_ms"), c.get("candidate_ms")
        if isinstance(b, (int, float)) and isinstance(x, (int, float)) and b > 0 and x > 0:
            out[str(c.get("case"))] = (float(b), float(x))
    return out


def roofline_progress(times: dict[str, tuple[float, float]], roof: dict,
                      case_cap: float | None = CASE_PROGRESS_CAP) -> float | None:
    """AKA v2.0.0 progress P (before the slowest-case discount), each case also clipped at ``case_cap``
    (None gives AKA's exact P); None when the timed cases are not the roofline's."""
    if not times or set(times) != set(roof):
        return None
    terms = []
    for case, (b_ms, x_ms) in times.items():
        b_us, e_us, l_us = b_ms * 1000.0, float(roof[case]["estimate_us"]), float(roof[case]["bound_us"])
        room = math.log(max(MIN_HEADROOM, b_us / e_us))
        at_bound = max(1.0, (math.log(b_us) - math.log(l_us)) / room)
        if case_cap is not None:
            at_bound = min(case_cap, at_bound)
        change = math.log(b_ms / x_ms)
        moved = math.copysign(max(abs(change) - math.log(SPEEDUP_DEADBAND), 0.0), change)
        terms.append(min(at_bound, max(-1.0, moved / room)))
    return math.fsum(terms) / len(terms)


def catch_up(speedup: float | None) -> float:
    if not speedup or speedup <= 0:
        return 0.0
    return min(1.0, max(0.0, math.log(speedup / CATCH_UP_S0) / math.log(1.0 / CATCH_UP_S0)))


def hybrid_task_reward(correct: bool, speedup: float | None, progress: float,
                       weights: tuple[float, float, float] = HYBRID_WEIGHTS) -> float:
    if not correct:
        return 0.0
    wc, wk, wp = weights
    return wc + wk * catch_up(speedup) + wp * max(0.0, progress)


def hybrid_log_slope(times: dict, roof: dict, weights: tuple[float, float, float] = HYBRID_WEIGHTS) -> float:
    """d r_task / d log(speedup) when every case speeds up together, by a central difference."""
    h = 0.01

    def at(k: float) -> float:
        scaled = {c: (b, x * math.exp(-k)) for c, (b, x) in times.items()}
        p = roofline_progress(scaled, roof)
        s = math.exp(statistics.fmean(math.log(b / x) for b, x in scaled.values()))
        return hybrid_task_reward(True, s, p if p is not None else 0.0, weights)

    return round((at(h) - at(-h)) / (2 * h), 6)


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
