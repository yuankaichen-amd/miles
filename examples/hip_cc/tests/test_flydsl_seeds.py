"""Optimize/repair seeds (flydsl_rl/mine_seeds.py): grade classification, selection, re-grade agreement, the
60/25/15 mix, the seeded workspace and the mode in the prompt. No network, no docker.

    PYTHONPATH=<miles> python3 -m pytest -q examples/hip_cc/tests/test_flydsl_seeds.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "flydsl_rl")]

import cc_prompt  # noqa: E402
import cc_workspace  # noqa: E402
import hip_cc_sampling  # noqa: E402
import mine_seeds as ms  # noqa: E402

PASS = {"compiled": True, "correct": True, "audit": True, "stage": "correctness", "status": "PASS",
        "summary": "correctness: PASS (3 cases)\nperformance: geomean speedup 0.8x"}


def fail(summary: str, stage: str = "correctness", compiled: bool = True, audit: bool = True, **extra) -> dict:
    return {"compiled": compiled, "correct": False, "audit": audit, "stage": stage, "status": "FAIL",
            "speedup": 0.0, "summary": summary, **extra}


COMPILE_STAGE = fail("compile: FAIL\nIndentationError: unexpected indent (kernel.py, line 155)", "compile", False,
                     False)
DSL_ERROR = fail("correctness: FAIL (3 cases)\nDSLCompileError: 'arith.addi' op requires the same type for all "
                 "operands and results\n  case_0000: None: DSLCompileError: 'arith.addi' op")
TRACE_ERROR = fail("correctness: FAIL (3 cases)\nTypeError: too many positional arguments\n  case_0000: None: "
                   "TypeError: too many positional arguments")
MEMORY_FAULT = fail("correctness: FAIL (? cases)\ncorrectness: Invalid candidate.correctness evidence: Expected exactly "
                    "one ARENA_EVAL_RESULT= line; found 0\nstderr (tail):\nWarning: Queue error - "
                    "HSA_STATUS_ERROR_MEMORY_FAULT")
FAULT_IN_STDERR = fail("correctness: FAIL (? cases)\ncorrectness: Invalid candidate.correctness evidence",
                       failure_output={"exception": "x", "stderr_tail": "Memory access fault by GPU node-2"})
READ_ONLY = fail("correctness: FAIL (3 cases)\nAssertionError: Operator modified a read-only input")
MISMATCH = fail("correctness: FAIL (3 cases)\nAssertionError: correctness FAILED for: ['default_s42', 'perturbed_s1']"
                "\nevaluator output lines:\n  FAIL: default_s42 Tensor-likes are not close!\n  Mismatched elements: 3")
NON_FINITE = fail("correctness: FAIL (2 cases)\nAssertionError: correctness FAILED for: ['default_s42']\n"
                  "evaluator output lines:\n  FAIL: default_s42 non-finite output")
STUB = fail("compile: FAIL\nValueError: Missing or unimplemented declared candidate entrypoint; no baseline fallback",
            "compile", False, False)
TORCH_OP = fail("correctness: FAIL (2 cases)\nRuntimeError: Candidate issued non-preparation PyTorch operation "
                "aten::_local_scalar_dense; operator computation must use FlyDSL kernels")
CTYPES = fail("compile: FAIL\nValueError: Final operator must execute FlyDSL, not ctypes", "compile", False, False)
AUDIT = fail("correctness: FAIL\nsource audit rejected the candidate", audit=False)


@pytest.mark.parametrize("grade, kind", [
    (COMPILE_STAGE, "compile"), (DSL_ERROR, "compile"), (TRACE_ERROR, "compile"), (MEMORY_FAULT, "runtime"),
    (FAULT_IN_STDERR, "runtime"), (READ_ONLY, "runtime"), (MISMATCH, "numeric"), (NON_FINITE, "numeric"),
    (STUB, None), (TORCH_OP, None), (CTYPES, None), (AUDIT, None), (fail("correctness: FAIL"), None)])
def test_failure_kind(grade, kind):
    assert ms.failure_kind(grade) == kind
    assert ms.classify(grade) == (("R", kind) if kind else None)


@pytest.mark.parametrize("speedup, verdict", [(0.2, ("B", "pass")), (0.9, ("B", "pass")), (1.5, ("B", "pass")),
                                              (0.19, None), (1.51, None), (None, None)])
def test_classify_pass_range(speedup, verdict):
    assert ms.classify({**PASS, "speedup": speedup}) == verdict
    assert ms.failure_kind({**PASS, "speedup": speedup}) is None


def test_passed_needs_audit():
    assert ms.classify({**PASS, "speedup": 0.9, "audit": False}) is None


def test_agrees():
    assert ms.agrees("B", "pass", {**PASS, "speedup": 1.2})
    assert not ms.agrees("B", "pass", {**PASS, "speedup": 1.7})
    assert not ms.agrees("B", "pass", MISMATCH)
    assert ms.agrees("R", "numeric", MISMATCH)
    assert not ms.agrees("R", "numeric", MEMORY_FAULT)
    assert not ms.agrees("R", "runtime", {**PASS, "speedup": 1.0})
    assert not ms.agrees("R", "compile", None)


def cand(task, mode, kind, job, sha, episode="e"):
    return {"task_id": task, "mode": mode, "kind": kind, "run": "r", "job": job, "episode": f"{episode}-{sha}",
            "log_dir": "/x", "code_path": f"/x/{sha}", "code_sha": sha, "original": {}}


def test_select_caps_dedupes_and_prefers_new_jobs():
    cands = [cand("t/a", "B", "pass", "1", "s1"), cand("t/a", "B", "pass", "1", "s2"),
             cand("t/a", "B", "pass", "2", "s3"), cand("t/a", "B", "pass", "3", "s1"),
             cand("t/a", "B", "pass", "1", "s4")]
    out = ms.select(cands, per_task=2, reserve=2)
    assert [s["rank"] for s in out] == [0, 1, 2, 3]
    assert len({s["code_sha"] for s in out}) == 4
    primary = [s for s in out if s["primary"]]
    assert len(primary) == 2 and primary[0]["job"] != primary[1]["job"]
    assert all(s["seed_id"].startswith("t/a@B-") for s in out)


def test_select_balances_repair_kinds():
    cands = []
    for i in range(30):
        cands.append(cand(f"t/{i}", "R", "numeric", "1", f"n{i}"))
        cands.append(cand(f"t/{i}", "R", "numeric", "2", f"m{i}"))
        if i % 3 == 0:
            cands.append(cand(f"t/{i}", "R", "compile", "3", f"c{i}"))
        if i % 3 == 1:
            cands.append(cand(f"t/{i}", "R", "runtime", "3", f"r{i}"))
    primary = [s for s in ms.select(cands, per_task=2, reserve=0) if s["primary"]]
    kinds = Counter(s["kind"] for s in primary)
    assert kinds["compile"] == 10 and kinds["runtime"] == 10
    assert all(n <= 2 for n in Counter(s["task_id"] for s in primary).values())


def test_final_seeds_replaces_disagreeing_primary():
    rows = [{"seed_id": "a", "task_id": "t", "mode": "B", "rank": 0, "regrade": {}, "agree": False},
            {"seed_id": "b", "task_id": "t", "mode": "B", "rank": 1, "regrade": {}, "agree": True},
            {"seed_id": "c", "task_id": "t", "mode": "B", "rank": 2, "regrade": {}, "agree": True},
            {"seed_id": "d", "task_id": "t", "mode": "B", "rank": 3, "regrade": {}, "agree": True},
            {"seed_id": "e", "task_id": "t", "mode": "R", "rank": 0, "regrade": None, "agree": False}]
    assert [s["seed_id"] for s in ms.final_seeds(rows, 2)] == ["b", "c"]


def test_grade_once_retries_infra_then_returns_reply():
    class Client:
        def __init__(self, replies):
            self.replies, self.calls = list(replies), []

        def call(self, method, path, payload, **kw):
            self.calls.append((method, path, payload))
            return self.replies.pop(0)

    from hip_grader_client import Result
    client = Client([Result("infra", 503, None, "busy"), Result("ok", 200, {"score": 0.0, **MISMATCH})])
    grade, attempts = ms.grade_once(client, {"episode": "x"}, backoff=(0, 0), sleep=lambda s: None)
    assert grade["summary"] == MISMATCH["summary"] and [a["kind"] for a in attempts] == ["infra", "ok"]
    assert client.calls[0][:2] == ("POST", "/grade")
    rejected = Client([Result("rejected", 400, {"error": "bad"})])
    assert ms.grade_once(rejected, {}, backoff=(0,), sleep=lambda s: None)[0] is None


def label_row(task, roof=True):
    label = {"task_id": task, "split": "flydsl-train", "task_version": "v1", "workspace_dir": f"/ws/{task}",
             "implemented": False, "pipeline": "A", "s_task": 3.0,
             "roofline": {"cases": {"case_0000": {"estimate_us": 2.0, "bound_us": 1.0}}} if roof else None,
             "roofline_fallback": not roof}
    return {"prompt": task, "label": label}


def seed(task, mode, kind, sha):
    return {"seed_id": f"{task}@{mode}-{sha}", "task_id": task, "mode": mode, "kind": kind, "run": "r", "job": "1",
            "episode": "e", "code_sha": sha}


def test_mix_shares_and_labels():
    labels = {f"t/{i}": label_row(f"t/{i}", roof=i % 2 == 0) for i in range(60)}
    seeds = ([seed(f"t/{i}", "B", "pass", f"b{i}") for i in range(10)]
             + [seed(f"t/{i}", "R", k, f"{k}{i}") for i, k in zip(range(9), ms.KINDS * 3, strict=True)])
    workspaces = {s["seed_id"]: Path(f"/seeded/{s['seed_id']}") for s in seeds}
    rows, report = ms.build_mix(labels, seeds, workspaces)
    assert report["a_copies"] == 1 and report["total"] == 100
    assert report["rows"] == {"A": 60, "B": 25, "R:compile": 5, "R:runtime": 5, "R:numeric": 5}
    by = Counter(r["label"]["pipeline"] for r in rows)
    assert by == {"A": 60, "B": 25, "R": 15}
    for r in rows:
        lab = r["label"]
        assert "roofline" in lab and "roofline_fallback" in lab
        if lab["pipeline"] == "A":
            assert lab == labels[lab["task_id"]]["label"]
        else:
            assert lab["implemented"] is True and lab["seed_mode"] == ms.MODES[lab["pipeline"]]
            assert lab["workspace_dir"] == f"/seeded/{lab['seed_id']}"
            assert lab["roofline"] == labels[lab["task_id"]]["label"]["roofline"]
    assert len({r["label"]["seed_id"] for r in rows if r["label"]["pipeline"] == "B"}) == 10


def test_mix_adds_a_copies_before_thinning():
    labels = {f"t/{i}": label_row(f"t/{i}") for i in range(12)}
    seeds = [seed(f"t/{i % 12}", "B", "pass", f"b{i}") for i in range(9)]
    rows, report = ms.build_mix(labels, seeds, {s["seed_id"]: Path("/w") for s in seeds}, max_a_copies=3)
    assert report["a_copies"] == 2 and report["seeds_used"]["B"] == 9 and report["rows"]["B"] == 10
    capped, report = ms.build_mix(labels, seeds, {s["seed_id"]: Path("/w") for s in seeds}, max_a_copies=1)
    assert report["a_copies"] == 1 and report["seeds_used"]["B"] == 5


def scratch_workspace(root: Path) -> Path:
    ws = root / "base"
    readme = cc_workspace._flydsl_v2_readme("torch2flydsl/t_x", "# T\nCompute module_fn.\n", ["flydsl_module_fn"],
                                            False)
    files = {"config.yaml": "schema_version: 2\ncandidate:\n  initial_state: unimplemented\ncc:\n  task_id: "
                            "torch2flydsl/t_x\n  task_version: v1\n  editable: [solution/]\n  target_arch: gfx950\n"
                            "  initial_state: unimplemented\n  entry_symbols: [\"flydsl_module_fn\"]\n",
             "README.md": readme, "solution/kernel.py": "def flydsl_module_fn(x):\n    raise NotImplementedError\n",
             "reference/model.py": "def module_fn(x):\n    return x\n"}
    for name, text in files.items():
        (ws / name).parent.mkdir(parents=True, exist_ok=True)
        (ws / name).write_text(text)
    return ws


BUNDLE = cc_workspace.BUNDLE_HEADER + json.dumps({"entry": "kernel.py", "files": {
    "kernel.py": "from helper import f\n\ndef flydsl_module_fn(x):\n    return f(x)\n", "helper.py": "f = abs\n"}})


@pytest.mark.parametrize("mode", ["optimize", "repair"])
def test_seed_workspace(tmp_path, mode):
    base = scratch_workspace(tmp_path)
    before = {p: p.read_bytes() for p in base.rglob("*") if p.is_file()}
    ws = tmp_path / "seeded"
    assert cc_workspace.render_flydsl_seed_workspace(base, ws, BUNDLE, mode, "torch2flydsl/t_x@B-1") == \
        ["helper.py", "kernel.py"]
    assert {p: p.read_bytes() for p in base.rglob("*") if p.is_file()} == before
    assert sorted(p.name for p in (ws / "solution").iterdir()) == ["helper.py", "kernel.py"]
    assert (ws / "reference/model.py").read_text() == (base / "reference/model.py").read_text()
    config = (ws / "config.yaml").read_text()
    assert "candidate:\n  initial_state: unimplemented\n" in config
    assert cc_prompt.initial_state(ws) == "implemented" and cc_prompt.seed_mode(ws) == mode
    readme = (ws / "README.md").read_text()
    assert cc_workspace.FLYDSL_STUB_START not in readme and cc_workspace.SEED_STARTS[mode] in readme
    with pytest.raises(cc_workspace.IsolationError):
        cc_workspace.render_flydsl_seed_workspace(base, ws, BUNDLE, mode, "x")
    with pytest.raises(cc_workspace.IsolationError):
        cc_workspace.render_flydsl_seed_workspace(ws, tmp_path / "again", BUNDLE, mode, "x")


def test_seed_workspace_takes_bare_kernel(tmp_path):
    ws = tmp_path / "seeded"
    cc_workspace.render_flydsl_seed_workspace(scratch_workspace(tmp_path), ws, "def flydsl_module_fn(x):\n    pass\n",
                                              "repair", "s")
    assert (ws / "solution/kernel.py").read_text().startswith("def flydsl_module_fn")


@pytest.mark.parametrize("mode", ["optimize", "repair"])
def test_prompt_names_mode(tmp_path, monkeypatch, mode):
    monkeypatch.setenv("CC_TARGET_LANGUAGE", "flydsl")
    base = scratch_workspace(tmp_path)
    ws = tmp_path / "seeded"
    cc_workspace.render_flydsl_seed_workspace(base, ws, BUNDLE, mode, "s")
    prompt = cc_prompt.build_prompt(ws, wall_s=3600, max_calls=0, best_graded=True, unlimited_checks=True)
    task_part = prompt.split("Hardware and implementation reference:")[0]
    assert cc_prompt.MODE_LINES[mode] in prompt
    assert "copy of the baseline" not in prompt and "unimplemented stub" not in prompt
    assert "FlyDSL baseline" not in task_part and "PyTorch baseline" in task_part
    editable = prompt.split("Editable implementation:\n", 1)[1].split("\n", 1)[0]
    assert "written earlier for this task" in editable and "solution/kernel.py is the entry point" in editable
    other = "repair" if mode == "optimize" else "optimize"
    assert cc_prompt.MODE_LINES[other] not in prompt
    for hint in ("compile failure", "runtime fault", "numeric", "mismatch", "memory fault", "crash"):
        assert hint not in task_part.lower()
    scratch = cc_prompt.build_prompt(base, wall_s=3600, max_calls=0, best_graded=True, unlimited_checks=True)
    assert "Mode:" not in scratch and "unimplemented stub" in scratch


def test_unknown_seed_mode_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("CC_TARGET_LANGUAGE", "flydsl")
    ws = scratch_workspace(tmp_path)
    (ws / "config.yaml").write_text((ws / "config.yaml").read_text() + "  seed_mode: polish\n")
    with pytest.raises(ValueError):
        cc_prompt.language(ws)


def test_pool_key_separates_seeded_rows(tmp_path):
    assert hip_cc_sampling.pool_key({"task_id": "t"}) == "t"
    assert hip_cc_sampling.pool_key({"task_id": "t", "seed_id": "t@R-1"}) == "t@R-1"
    stats = tmp_path / "stats.jsonl"
    stats.write_text(json.dumps({"task_id": "t", "kept": False}) + "\n"
                     + json.dumps({"task_id": "t", "key": "t@R-1", "kept": False}) + "\n"
                     + json.dumps({"task_id": "t", "key": "t@R-1", "kept": False}) + "\n")
    ts = hip_cc_sampling.TaskStats(str(stats))
    ts.refresh()
    assert ts.streak("t") == 1 and ts.streak("t@R-1") == 2
