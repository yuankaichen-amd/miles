"""The Claude Code task prompt for one rendered workspace (plan §1 "Workspace and prompt", Hyperloom study §2.3).

AKA's structure (task, workspace, editable file, instructions, checks, hardware context) with this
harness's check commands, AKA's two gfx950 cheat sheets inline (numbers reconciled with /kb,
self-profiling replaced by ``aka-eval counters``) and a one-line pointer to /kb.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

PROMPT_DIR = Path(__file__).resolve().parent / "prompt"
CHEATSHEETS = ("MI355X_architecture.md", "hip_cheatsheet.md")


KB_CLAUSES = (" and read `/kb/common_methodology/profiling/counters.md`",)


def hardware_context(with_kb: bool = True) -> str:
    parts = [re.sub(r"^<!--.*?-->\n", "", (PROMPT_DIR / name).read_text(), flags=re.S) for name in CHEATSHEETS]
    text = "\n\n---\n\n".join(parts)
    if not with_kb:
        for clause in KB_CLAUSES:
            text = text.replace(clause, "")
        if "/kb" in text:
            raise ValueError("a cheat sheet mentions /kb outside KB_CLAUSES")
    else:
        text += ("\n\n---\n\nDeeper reference cards on MI355X hardware, bottleneck triage, optimization levers and HIP "
                 "are in /kb (read-only). Start at /kb/INDEX.md and open a card only when it is relevant.\n")
    return text


def rate_clause(tok_s: float | None) -> str:
    if not tok_s:
        return ("Reasoning is generated at about 100 tokens per second, so long reasoning uses up both: 6,000 tokens "
                "of thinking take a minute.")
    minutes = 6000 / tok_s / 60
    span = "a minute" if round(minutes) <= 1 else f"about {round(minutes):g} minutes"
    return (f"Reasoning is generated at about {tok_s:g} tokens per second, so long reasoning uses up both: 6,000 "
            f"tokens of thinking take {span}.")


def budget_section(wall_s: float, max_calls: int) -> list[str]:
    minutes = int(round(wall_s / 60))
    tok_s = float(os.environ.get("CC_PROMPT_TOK_S") or 0) or None
    calls = (f"{minutes} minutes of wall clock and {max_calls} model calls in total" if max_calls >= 0
             else f"{minutes} minutes of wall clock in total (no limit on model calls; the context window still ends "
                  "the session)")
    return [
        "Budget (hard limits; the session is cut off without warning when either runs out):",
        f"- {calls}. {rate_clause(tok_s)}",
        "- Only the final solution/kernel.hip is graded. If time runs out before you have written a kernel that "
        "compiles and is correct, the episode scores 0 however good your plan was.",
        "- So work in this order: (1) within the first few minutes, write a simple, straightforward kernel that "
        "is correct (plain loops over global memory are fine) to solution/kernel.hip and run `aka-eval compile`; "
        "(2) fix it until `aka-eval correctness` passes; (3) only then optimize, re-checking correctness after each "
        "change, and stop optimizing well before the time runs out.",
        "- Prefer short reasoning followed by an action. You will see the time and calls left after each tool result."
        if max_calls >= 0 else "- Prefer short reasoning followed by an action. You will see the time used after each "
        "tool result.",
        "",
    ]


# Check lines as (capped text, uncapped text); a negative budget selects the uncapped one.
CHECK_LINES = {
    "compile": ("(up to 20 per episode)", "(no limit)"),
    "correctness": ("(up to 10; the same code twice is not charged)", "(no limit)"),
    "performance": ("(up to 4)", "(no limit)"),
    "counters": ("(1; may be unavailable)", "(may be unavailable)"),
}


def check_limit(budgets: dict | None, action: str) -> str:
    capped, uncapped = CHECK_LINES[action]
    return uncapped if budgets and budgets.get(action, 0) < 0 else capped


def build_prompt(workspace: Path, *, with_kb: bool = True, wall_s: float = 1200, max_calls: int = 40,
                 budgets: dict | None = None) -> str:
    readme = (workspace / "README.md").read_text()
    if not with_kb:
        from cc_workspace import KB_POINTER  # noqa: PLC0415

        readme = readme.replace(KB_POINTER, "")
    task_id = readme.splitlines()[0].removeprefix("# ").strip()
    lines = [
        f"Task: {task_id}",
        "Workspace: /workspace",
        "Target GPU: AMD Instinct MI355X (gfx950). Your container has no GPU; checks run on MI355X remotely.",
        "Required final implementation backend: hip",
        "",
        "Editable implementation:",
        "- solution/kernel.hip: implementation file (the only file that is graded)",
        "",
        *budget_section(wall_s, max_calls),
        "Task instructions from README.md:",
        readme,
        "Candidate checks (run from /workspace):",
        "- aka-eval compile: local gfx950 build, source audit and per-kernel register/LDS/occupancy report "
        f"{check_limit(budgets, 'compile')}",
        f"- aka-eval correctness: MI355X correctness against the PyTorch reference {check_limit(budgets, 'correctness')}",
        f"- aka-eval performance: MI355X time per workload against the PyTorch baseline {check_limit(budgets, 'performance')}",
        "- aka-eval counters: MI355X hardware counters, once correctness passes on that code "
        f"{check_limit(budgets, 'counters')}",
        "- aka-eval status: remaining budgets",
        "A check reported as unavailable is not counted. Re-run compile and correctness after changing the kernel.",
        "",
        "Keep reference/, _aka_eval/ and config.yaml unchanged. Do not call PyTorch, rocBLAS or hipBLAS from the "
        "kernel, memoize outputs, or special-case inputs. The final solution/kernel.hip is compiled, checked for "
        "correctness and timed against the PyTorch baseline on MI355X after you finish; only a geometric-mean "
        "speedup above 1.05x earns reward.",
        "",
        "Hardware and implementation reference:",
        hardware_context(with_kb),
    ]
    return "\n".join(lines)
