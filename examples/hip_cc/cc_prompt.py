"""The Claude Code task prompt for one rendered workspace (plan §1 "Workspace and prompt", Hyperloom study §2.3).

AKA's structure (task, workspace, editable file, instructions, checks, hardware context) with this
harness's check commands, AKA's two gfx950 cheat sheets inline (numbers reconciled with /kb,
self-profiling replaced by ``aka-eval counters``) and a one-line pointer to /kb.

``best_graded`` matches a runner that tracks the fastest correct, timed kernel and grades the better of it
and the final file (``EpisodeSpec.track_best``). ``CC_TARGET_LANGUAGE`` (hip | flydsl) selects the language
profile; ``unlimited_checks`` and ``max_calls <= 0`` drop the per-check caps and the model-call cap.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, replace
from pathlib import Path

PROMPT_DIR = Path(__file__).resolve().parent / "prompt"
KB_CLAUSES = (" and read `/kb/common_methodology/profiling/counters.md`",)


@dataclass(frozen=True)
class Language:
    backend: str
    kernel_file: str
    cheatsheets: tuple[str, ...]
    kb_topic: str
    order: str
    baseline: str
    rules: str
    implemented: bool


LANGUAGES = {
    "hip": Language(
        backend="hip", kernel_file="solution/kernel.hip", cheatsheets=("MI355X_architecture.md", "hip_cheatsheet.md"),
        kb_topic="HIP",
        order="- So work in this order: (1) within the first few minutes, write a simple, straightforward kernel "
              "that is correct (plain loops over global memory are fine) to {kernel} and run `aka-eval compile`; "
              "(2) fix it until `aka-eval correctness` passes; (3) only then optimize, re-checking correctness "
              "after each change, and stop optimizing well before the time runs out.",
        baseline="PyTorch baseline",
        rules="Do not call PyTorch, rocBLAS or hipBLAS from the kernel, memoize outputs, or special-case inputs.",
        implemented=False),
    "flydsl": Language(
        backend="flydsl (FlyDSL 0.3.2)", kernel_file="solution/kernel.py",
        cheatsheets=("MI355X_architecture.md", "flydsl_cheatsheet.md"), kb_topic="FlyDSL 0.3.2",
        order="- So work in this order: (1) read the provided implementation under solution/ and run `aka-eval "
              "performance` on it unchanged to see the baseline time per workload; (2) make one targeted change "
              "at a time, running `aka-eval compile` and then `aka-eval performance` after each; (3) keep the "
              "fastest correct version in solution/ and stop editing well before the time runs out.",
        baseline="FlyDSL baseline",
        rules=("All computation must run in FlyDSL kernels (PyTorch only for allocation and views, no other kernel "
               "language or production package); do not memoize outputs or special-case inputs."),
        implemented=True),
}


FLYDSL_SCRATCH = replace(
    LANGUAGES["flydsl"],
    order="- So work in this order: (1) within the first few minutes, write a simple, straightforward FlyDSL kernel "
          "that is correct to {kernel} and run `aka-eval compile`; (2) fix it until `aka-eval correctness` passes; "
          "(3) only then optimize, running `aka-eval performance` after each change, and stop optimizing well "
          "before the time runs out.",
    baseline="PyTorch baseline", implemented=False)

# Seeded torch2flydsl workspaces (config.yaml ``cc: seed_mode``): an earlier episode's final kernel, timed like the
# from-scratch task against the PyTorch baseline. The repair wording must not say how the seed fails.
FLYDSL_OPTIMIZE = replace(
    FLYDSL_SCRATCH,
    order="- So work in this order: (1) read the implementation under solution/ and run `aka-eval performance` on it "
          "unchanged to see its time per workload; (2) make one targeted change at a time, running `aka-eval compile` "
          "and then `aka-eval performance` after each; (3) keep the fastest correct version in solution/ and stop "
          "editing well before the time runs out.",
    implemented=True)
FLYDSL_REPAIR = replace(
    FLYDSL_SCRATCH,
    order="- So work in this order: (1) read the implementation under solution/ and run `aka-eval correctness` on it "
          "unchanged; (2) fix it until `aka-eval correctness` passes; (3) only then optimize, running `aka-eval "
          "performance` after each change, and stop optimizing well before the time runs out.",
    implemented=True)
SEED_PROFILES = {"optimize": FLYDSL_OPTIMIZE, "repair": FLYDSL_REPAIR}
MODE_LINES = {
    "optimize": "Mode: optimize. solution/ already holds a correct FlyDSL kernel for this task; make it faster.",
    "repair": "Mode: repair. solution/ holds a FlyDSL kernel for this task that fails the grader's checks; make it "
              "correct, then make it fast.",
}


def language(workspace: Path | None = None) -> Language:
    """The language profile; a FlyDSL workspace whose config.yaml marks it ``initial_state: unimplemented``
    (a schema-v2 torch2flydsl task) is written from scratch against the PyTorch baseline, and one with a ``seed_mode``
    starts from an earlier kernel to optimize or repair."""
    lang = LANGUAGES[os.environ.get("CC_TARGET_LANGUAGE", "hip")]
    if lang is LANGUAGES["flydsl"] and workspace is not None:
        mode = seed_mode(workspace)
        if mode is not None:
            return SEED_PROFILES[mode]
        if initial_state(workspace) == "unimplemented":
            return FLYDSL_SCRATCH
    return lang


def _cc_field(workspace: Path, name: str) -> str | None:
    config = Path(workspace, "config.yaml")
    if not config.is_file():
        return None
    match = re.search(rf"^cc:\n(?:  .*\n)*?  {name}: (\S+)$", config.read_text(), flags=re.M)
    return match.group(1) if match else None


def initial_state(workspace: Path) -> str | None:
    return _cc_field(workspace, "initial_state")


def seed_mode(workspace: Path) -> str | None:
    """``optimize`` or ``repair`` for a seeded workspace, else None."""
    mode = _cc_field(workspace, "seed_mode")
    if mode is not None and mode not in SEED_PROFILES:
        raise ValueError(f"{workspace}: unknown seed_mode {mode!r}")
    return mode


def hardware_context(with_kb: bool = True, lang: Language | None = None) -> str:
    lang = lang or language()
    parts = [re.sub(r"^<!--.*?-->\n", "", (PROMPT_DIR / name).read_text(), flags=re.S) for name in lang.cheatsheets]
    text = "\n\n---\n\n".join(parts)
    if not with_kb:
        for clause in KB_CLAUSES:
            text = text.replace(clause, "")
        if "/kb" in text:
            raise ValueError("a cheat sheet mentions /kb outside KB_CLAUSES")
    else:
        text += (f"\n\n---\n\nDeeper reference cards on MI355X hardware, bottleneck triage, optimization levers and "
                 f"{lang.kb_topic} are in /kb (read-only). Start at /kb/INDEX.md and open a card only when it is "
                 "relevant.\n")
    return text


def budget_section(wall_s: float, max_calls: int, best_graded: bool = False, lang: Language | None = None,
                   compact_at: int = 0, final_round: bool = False) -> list[str]:
    lang = lang or language()
    minutes = int(round(wall_s / 60))
    kernel = lang.kernel_file
    if final_round:
        graded = ("- Only the kernel in solution/ when the session ends is graded; earlier versions are not. When the "
                  "budget is nearly used (about 3 minutes or 8K tokens of context left) a harness note starts a short "
                  "final round: put the kernel you want graded in solution/ (`aka-eval submit PATH` copies a file or "
                  "directory there and runs one more correctness check on it). If no correct kernel is in solution/ at "
                  "the end, the episode scores 0.")
    elif best_graded:
        graded = ("- Grading: when the session ends, the better of two kernels is graded: your final "
                  f"{kernel}, and the fastest kernel that passed correctness in an `aka-eval performance` "
                  "check. A correct, timed kernel is never lost to a later broken edit. If you never get a kernel "
                  "that compiles and is correct, the episode scores 0 however good your plan was.")
    else:
        graded = (f"- Only the final {kernel} is graded. If time runs out before you have written a kernel "
                  "that compiles and is correct, the episode scores 0 however good your plan was.")
    if max_calls > 0:
        limits = (f"- {minutes} minutes of wall clock and {max_calls} model calls in total. Reasoning is generated at "
                  "about 100 tokens per second, so long reasoning uses up both: 6,000 tokens of thinking take a minute.")
        left = "You will see the time and calls left after each tool result."
    elif compact_at:
        limits = (f"- {minutes} minutes of wall clock in total; there is no limit on model calls. When the "
                  f"conversation reaches about {compact_at // 1000}K tokens it is summarized automatically and you "
                  "continue from the summary, so keep notes you will need (best kernel so far, check results, what "
                  "failed) in workspace files. Reasoning is generated at about 100 tokens per second: 6,000 tokens of "
                  "thinking take a minute.")
        left = "You will see the time and context used after each tool result."
    else:
        limits = (f"- {minutes} minutes of wall clock in total and a fixed context window; there is no limit on model "
                  "calls. Reasoning is generated at about 100 tokens per second: 6,000 tokens of thinking take a "
                  "minute.")
        left = "You will see the time and context used after each tool result."
    return [
        ("Budget (hard limits; a final round starts when either is nearly used up):" if final_round else
         "Budget (hard limits; the session is cut off without warning when either runs out):"),
        limits,
        graded,
        lang.order.format(kernel=kernel),
        f"- Prefer short reasoning followed by an action. {left}",
        "",
    ]


def _checks(best_graded: bool, unlimited: bool, lang: Language) -> list[str]:
    cap = (lambda text: "") if unlimited else (lambda text: text)
    if best_graded:
        performance = ("- aka-eval performance: MI355X correctness first (unless this exact code already has a "
                       "correctness result; counted as a correctness check), then, only if it is correct, time per "
                       f"workload against the {lang.baseline}, the speedup and the score it would get"
                       + cap(" (up to 4; a kernel that fails correctness is not charged a performance check)"))
    else:
        performance = f"- aka-eval performance: MI355X time per workload against the {lang.baseline}" + cap(" (up to 4)")
    performance += ("\n  A performance check takes about 3-5 minutes (correctness takes about 1); run each check as one "
                    "foreground command and wait for it.")
    compile_text = ("local gfx950 build, source audit and per-kernel register/LDS/occupancy report"
                    if lang.backend == "hip" else "local syntax check and FlyDSL 0.3.2 import of solution/ (no GPU; the "
                    "source audit runs with the MI355X checks)")
    return [
        "Candidate checks (run from /workspace):",
        f"- aka-eval compile: {compile_text}" + cap(" (up to 20 per episode)"),
        "- aka-eval correctness: MI355X correctness against the PyTorch reference"
        + cap(" (up to 10; the same code twice is not charged)") + ("" if not unlimited else
                                                                   " (the same code twice is not re-run)"),
        performance,
        *(["- aka-eval counters: MI355X hardware counters, once correctness passes on that code (1; may be unavailable)"]
          if lang.backend == "hip" else []),
        "- aka-eval status: " + ("checks used so far" if unlimited else "remaining budgets"),
        ("There is no per-check limit; each check costs one tool call and wall-clock time. " if unlimited else "")
        + "A check reported as unavailable is not counted. Re-run compile and correctness after changing the kernel.",
    ]


def run_section(lang: Language) -> list[str]:
    return [
        "Running code on the GPU (`aka-eval run`):",
        "- Your container has no GPU, and the checks above report only pass/fail per case plus the grader's error "
        "detail. To see what your kernel actually computes, use `aka-eval run`: it runs any shell command once on a "
        "real MI355X (one whole GPU), with the grader's torch, FlyDSL 0.3.2 and aiter, and prints its exit code, "
        "stdout and stderr. It has no network.",
        "- Each run starts from a fresh copy of the task package, the command's working directory: model.py (the "
        "reference, same as reference/model.py), cases.json, task_runtime.py, test_kernel_harness.py, scripts/ and "
        "config.yaml, with every file under solution/ placed beside them (so solution/kernel.py is kernel.py, as when "
        "graded). Each file or directory you name with -f is added at its /workspace-relative path. Nothing persists "
        "between runs, and JIT caches start cold.",
        "- Example: write scratch/check.py that imports kernel and model, runs both on a few shapes from cases.json "
        "and prints the max absolute and relative error and where the mismatches are; then "
        "`aka-eval run -f scratch/check.py -- python3 scratch/check.py`. "
        "`aka-eval run -- python3 scripts/evaluate.py candidate correctness` runs the grader's own correctness "
        "harness with its full output.",
        "- Use it to debug numerics (compare against model.py, print intermediate tiles, test one layout or scale "
        "hypothesis at a time) and to sweep configs or time variants with your own script.",
        "- `-t SECONDS` sets the run's timeout (default 300, at most 600). There is no limit on the number of runs; "
        "each costs one tool call and wall-clock time, and runs wait behind grading work for the GPU. Runs never "
        "affect grading: only `aka-eval correctness` and `performance` results and the graded kernel count.",
        "",
    ]


def build_prompt(workspace: Path, *, with_kb: bool = True, wall_s: float = 1200, max_calls: int = 40,
                 best_graded: bool = False, unlimited_checks: bool = False, gpu_run: bool = False,
                 compact_at: int = 0, final_round: bool = False) -> str:
    lang = language(workspace)
    readme = (workspace / "README.md").read_text()
    if not with_kb:
        from cc_workspace import FLYDSL_KB_POINTER, KB_POINTER  # noqa: PLC0415

        readme = readme.replace(KB_POINTER, "").replace(FLYDSL_KB_POINTER, "")
    task_id = readme.splitlines()[0].removeprefix("# ").strip()
    if final_round:
        final = (f"The kernel in solution/ at the end is checked for correctness and timed against the {lang.baseline} "
                 "on MI355X; the reward grows with its geometric-mean speedup, and an incorrect kernel earns nothing.")
    elif best_graded:
        final = ("The kernel graded at the end (see Grading above) is compiled, checked for correctness and timed "
                 f"against the {lang.baseline} on MI355X; only a geometric-mean speedup above 1.05x earns reward.")
    else:
        final = (f"The final {lang.kernel_file} is compiled, checked for correctness and timed against the "
                 f"{lang.baseline} on MI355X after you finish; only a geometric-mean speedup above 1.05x earns reward.")
    mode = seed_mode(workspace) if lang in SEED_PROFILES.values() else None
    if mode == "optimize":
        editable = (f"- solution/: the implementation, starting from a correct FlyDSL kernel written earlier for this "
                    f"task; {lang.kernel_file} is the entry point and every file under solution/ is graded with it")
    elif mode == "repair":
        editable = (f"- solution/: the implementation, starting from a FlyDSL kernel written earlier for this task "
                    f"that fails the grader's checks; {lang.kernel_file} is the entry point and every file under "
                    "solution/ is graded with it")
    elif lang is FLYDSL_SCRATCH:
        editable = (f"- solution/: the implementation; {lang.kernel_file} starts as an unimplemented stub and is the "
                    "entry point, and every file under solution/ is graded with it")
    elif not lang.implemented:
        editable = f"- {lang.kernel_file}: implementation file (the only file that is graded)"
    else:
        editable = (f"- solution/: the implementation, starting as a copy of the baseline; {lang.kernel_file} is the "
                    "entry point and every file under solution/ is graded with it")
    lines = [
        f"Task: {task_id}",
        "Workspace: /workspace",
        "Target GPU: AMD Instinct MI355X (gfx950). Your container has no GPU; checks run on MI355X remotely"
        + (", and `aka-eval run` runs your own scripts there." if gpu_run else "."),
        f"Required final implementation backend: {lang.backend}",
        *([MODE_LINES[mode]] if mode else []),
        "",
        "Editable implementation:",
        editable,
        "",
        *budget_section(wall_s, max_calls, best_graded, lang, compact_at, final_round),
        "Task instructions from README.md:",
        readme,
        *_checks(best_graded, unlimited_checks, lang),
        "",
        *(run_section(lang) if gpu_run else []),
        f"Keep reference/, _aka_eval/ and config.yaml unchanged. {lang.rules} " + final,
        "",
        "Hardware and implementation reference:",
        hardware_context(with_kb, lang),
    ]
    return "\n".join(lines)
