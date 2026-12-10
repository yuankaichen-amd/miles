"""aka_flydsl: the Crusoe MI355X grader for AKA schema-v3 FlyDSL tasks (single-GPU scenarios).

Speaks the protocol the hip_cc harness already uses with ``aka_hip``:

    GET  /health                          {"ok", "executors": [{"executor": "aka_flydsl", "workers", "healthy", ...}]}
    POST /tool/correctness                {episode, seq, task_id, task_version, code} -> verdict
    POST /tool/performance                same -> MI355X timing against the FlyDSL baseline, speedup_geomean
    POST /tool/counters                   501 (not offered)
    POST /grade                           {episode, task_id, task_version, code} -> {compiled, correct, audit,
                                          method_consistent, speedup, score}
    POST /run                             {task_id, task_version, files, cmd, timeout_s} -> {exit_code, stdout,
                                          stderr, wall_s, timed_out, ...}: a command in a fresh task copy on one
                                          GPU slot, run by the no-network ``runner`` sidecar (lowest priority)

A failed correctness verdict carries the evaluator's own evidence: v3 cases get their worst comparison metrics,
v2 replies get ``failure_output`` (the harness's per-shape lines, the exception and stdout/stderr tails).

``code`` is a solution bundle (``#aka-solution-bundle v1`` + JSON ``{"entry", "files"}``; built by the harness's
``cc_workspace.solution_bundle`` and the rollout image's ``aka-eval``). Every request gets a fresh workspace:
the task package is copied, AKA's ``render_workspace(target_language="flydsl")`` writes the evaluator and
contract, and ``solution/`` is replaced by the bundle. AKA's own ``run_action`` runs each action under the
harness guard; nothing here re-implements correctness, timing or scoring:

* correctness: candidate compile, then correctness on every case of the validate-task manifest;
* performance check: compile, then fresh performance processes in a B C C B block, per-case means,
  ``calculate_average_speedup`` (geomean) when methods and workloads are consistent;
* grade: compile, correctness, then AKA's final evaluation order (``evaluation_order``: B C C B twice) and
  ``score`` (max(0, 1 - 1.05/s)); the baseline is re-verified for correctness once per task per process.

One worker per GPU: a request holds one GPU slot (``HIP_VISIBLE_DEVICES``) for all its processes, so a
baseline and its candidate are always timed on the same GPU. Multi-GPU scenarios are refused.

``--v2-root`` adds task roots of schema-v2 packages (``tasks/<group>/<name>/config.yaml``, e.g. an export of an older
AKA commit's ``tasks/torch2flydsl``), run by the same pinned AKA library. Their ids are ``<group>/<name>``, and a
request's ``task_version`` is checked against the commit of the task's own root (``AKA_COMMIT`` or git). A v2
request gets two copies of the package: validate-task and the baseline run in the untouched copy, as in AKA's
``TaskSession``; the candidate runs in the other, where the harness guard is snapshotted before the bundle's flat
files are written at the package root (replacing ``kernel.py``). A bundle file that would replace any other
package file fails the candidate. Both copies get the pinned library's ``_aka_benchmark.py`` beside the modules
that import it, as AKA's v2 runs did. Schema-v3 tasks are handled exactly as before.

Run from an AgentKernelArena checkout at the pinned commit, inside AKA's MI355X runtime image:

    PYTHONPATH=$AKA python3 executor.py serve --aka $AKA --port 18300 --token-file T --gpus 0,1,2,3,4,5,6,7
    PYTHONPATH=$AKA python3 executor.py qualify --aka $AKA --out qual.jsonl --gpus 0,...,7 [--tasks ...]
    python3 executor.py route --port 18370 --token-file T --upstreams http://n1:18300,http://n2:18300,...
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import hmac
import itertools
import json
import logging
import os
import queue
import re
import resource
import shutil
import signal
import socket
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

EXECUTOR = "aka_flydsl"
BUNDLE_HEADER = "#aka-solution-bundle v1\n"
MAX_BUNDLE_BYTES = 4 * 1024 * 1024
FILE_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")
CHECK_ORDER = ("baseline", "candidate", "candidate", "baseline")
PERF_RETRIES = 2
SUMMARY_CHARS = 8000
FAILURE_LINES_CHARS = 3000
EVIDENCE_MARK = "ARENA_EVAL_RESULT"
DIAG_LINE = re.compile(r"(?i)worst|norm=|tol=|rel_max|max_delta|error|exception|traceback|mismatch|gate|"
                       r"^\s*(PASS|FAIL|SKIP|ASSERTION|Status:|correctness:)")
PRIORITY = {"grade": 0, "qualify": 0, "correctness": 1, "performance": 1, "run": 2}
RUN_MAX_TIMEOUT_S = 600.0
RUN_DEFAULT_TIMEOUT_S = 60.0
RUN_OUTPUT_CHARS = 24000
RUN_MAX_FILES = 256
RUN_MAX_CMD = 16384
RUN_UIDS = range(61000, 61128)
RUNNER_SOCKET = "runner.sock"
log = logging.getLogger(EXECUTOR)


class Rejected(ValueError):
    """A request the executor will not run (HTTP 400): never a verdict on the kernel."""


class CandidateFault(RuntimeError):
    """A candidate action produced no valid evidence (e.g. no ARENA_EVAL_RESULT line) or broke the harness guard:
    a failed verdict on the kernel, not a grader error."""


def decode_bundle(code: str) -> dict[str, str]:
    """``solution/`` files of a bundle, validated as AKA's flat package (``kernel.py`` entry, no subdirectories
    for Python sources, no ``__init__.py``)."""
    if not isinstance(code, str) or not code.startswith(BUNDLE_HEADER):
        raise Rejected("code is not an aka solution bundle")
    if len(code.encode()) > MAX_BUNDLE_BYTES:
        raise Rejected(f"bundle over {MAX_BUNDLE_BYTES} bytes")
    try:
        body = json.loads(code[len(BUNDLE_HEADER):])
    except ValueError as exc:
        raise Rejected(f"bundle is not JSON: {exc}") from exc
    files = body.get("files") if isinstance(body, dict) else None
    if body.get("entry") != "kernel.py" or not isinstance(files, dict) or "kernel.py" not in files:
        raise Rejected("bundle has no kernel.py entry")
    for path, text in files.items():
        parts = path.split("/")
        if not isinstance(text, str) or any(not FILE_NAME.match(p) for p in parts) or ".." in parts:
            raise Rejected(f"bad file name in bundle: {path!r}")
        if parts[-1] == "__init__.py" or (len(parts) > 1 and parts[-1].endswith(".py")):
            raise Rejected(f"solution/ is one flat package: no __init__.py or nested .py ({path})")
    return files


def _root_commit(root: Path, min_len: int, *, file_first: bool = False) -> str:
    """An exported task tree (``file_first``) may sit inside another repository, so its AKA_COMMIT wins."""
    pinned = (root / "AKA_COMMIT").read_text().split()[0] if (root / "AKA_COMMIT").is_file() else ""
    commit = pinned if file_first else ""
    if not commit:
        commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True,
                                text=True).stdout.strip()
    if not commit:
        commit = pinned
    if len(commit) < min_len:
        raise RuntimeError(f"cannot tell the AKA commit of {root}")
    return commit


class Aka:
    """The pinned AgentKernelArena checkout: task discovery, workspaces and actions."""

    def __init__(self, root: Path, v2_roots: list[Path] = ()):
        self.root = Path(root).resolve(strict=True)
        sys.path.insert(0, str(self.root))
        from src import evaluator, score, task_contract, task_execution, task_protocol, task_spec, testcases  # noqa
        from src.harness_guard import snapshot_workspace_harness, verify_workspace_harness  # noqa: PLC0415

        self.evaluator, self.score, self.tc = evaluator, score, task_contract
        self.run_action, self.ExecError = task_execution.run_action, task_execution.TaskExecutionError
        self.protocol, self.task_spec, self.testcases = task_protocol, task_spec, testcases
        self.snapshot, self.verify = snapshot_workspace_harness, verify_workspace_harness
        self.commit = _root_commit(self.root, 12)
        self.tasks = self._discover()
        self.roots = [{"schema": 3, "root": str(self.root), "commit": self.commit, "tasks": len(self.tasks)}]
        for v2_root in v2_roots:
            v2_root = Path(v2_root).resolve(strict=True)
            commit = _root_commit(v2_root, 7, file_first=True)
            found = self._discover_v2(v2_root, commit)
            clash = sorted(set(found) & set(self.tasks))
            if clash:
                raise RuntimeError(f"task ids of {v2_root} already exist: {clash[:5]}")
            self.tasks.update(found)
            self.roots.append({"schema": 2, "root": str(v2_root), "commit": commit, "tasks": len(found)})

    def _discover(self) -> dict[str, dict]:
        import yaml  # noqa: PLC0415

        found = {}
        for task_file in sorted((self.root / "tasks").glob("flydsl/*/*/*/task.yaml")):
            task_id = task_file.parent.relative_to(self.root / "tasks").as_posix()
            raw = yaml.safe_load(task_file.read_text())
            found[task_id] = {"dir": task_file.parent, "config": task_file, "schema": 3, "commit": self.commit,
                              "world_size": int((raw.get("distributed") or {}).get("world_size", 1))}
        return found

    @staticmethod
    def _discover_v2(root: Path, commit: str) -> dict[str, dict]:
        import yaml  # noqa: PLC0415

        found = {}
        for config in sorted((root / "tasks").glob("*/*/config.yaml")):
            if yaml.safe_load(config.read_text()).get("schema_version") != 2:
                continue
            task_id = config.parent.relative_to(root / "tasks").as_posix()
            found[task_id] = {"dir": config.parent, "config": config, "schema": 2, "commit": commit, "world_size": 1}
        return found

    def spec(self, task_id: str):
        return self.task_spec.load_task_spec(self.tasks[task_id]["config"], task_id=task_id,
                                             target_language="flydsl")

    def workspace(self, task_id: str, parent: Path, files: dict[str, str] | None) -> Path:
        """A fresh rendered workspace; ``files`` (a bundle) replaces the baseline copy in solution/."""
        ws = parent / "ws"
        shutil.copytree(self.tasks[task_id]["dir"], ws, ignore=shutil.ignore_patterns("__pycache__"))
        self.tc.render_workspace(self.tasks[task_id]["dir"], ws, task_id=task_id, target_language="flydsl")
        if files is not None:
            shutil.rmtree(ws / "solution")
            for path, text in files.items():
                target = ws / "solution" / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(text, encoding="utf-8")
        return ws

    def _v2_copy(self, package: Path, target: Path) -> None:
        shutil.copytree(package, target, ignore=shutil.ignore_patterns("__pycache__"))
        # AKA's own v2 runs (main.py's materialize_perf_helpers_in_workspace) put the canonical timing helper
        # beside every module that imports it; the pinned library no longer does that for v2 kernel tasks.
        helper = (self.root / "src/tools/perf/aka_benchmark.py").read_text()
        for importer in [p for p in target.rglob("*.py") if p.name != "_aka_benchmark.py"]:
            if "_aka_benchmark" in importer.read_text(errors="replace"):
                (importer.parent / "_aka_benchmark.py").write_text(helper)

    def run_workspace(self, task_id: str, parent: Path, files: dict[str, str]) -> Path:
        """A /run workspace: the task as a grade's candidate copy gets it, then ``files`` written relative to its
        root (any file may be replaced; the copy is never graded)."""
        if self.tasks[task_id]["schema"] == 2:
            ws = parent / "ws"
            self._v2_copy(self.tasks[task_id]["dir"], ws)
        else:
            ws = self.workspace(task_id, parent, None)
        for path, text in files.items():
            target = ws / path
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(text, encoding="utf-8")
            except OSError as exc:
                raise Rejected(f"cannot write {path!r}: {exc.strerror}") from exc
        return ws

    def v2_workspaces(self, task_id: str, parent: Path, files: dict[str, str] | None, spec):
        """(candidate workspace, untouched baseline workspace, harness snapshot, bundle error or None)."""
        package = self.tasks[task_id]["dir"]
        ws, base = parent / "ws", parent / "base"
        for target in (base, ws):
            self._v2_copy(package, target)
        guard = self.snapshot(ws, task_root=package, task_spec=spec)
        if files is None:
            return ws, base, guard, None
        editable = {edit.path for edit in spec.candidate.editable}
        shipped = {p.name for p in ws.iterdir()}
        for path in files:
            if "/" in path:
                return ws, base, guard, f"bundle file {path!r}: a v2 task takes flat files at the package root"
            if path in shipped and path not in editable:
                return ws, base, guard, f"bundle file {path!r} would replace a file the task ships"
        for path, text in files.items():
            (ws / path).write_text(text, encoding="utf-8")
        return ws, base, guard, None


class Session:
    """One request's workspace and GPU: runs actions and keeps their evidence for the reply."""

    def __init__(self, aka: Aka, task_id: str, gpu: str, parent: Path, files: dict[str, str] | None):
        self.aka, self.task_id, self.gpu = aka, task_id, gpu
        self.spec = aka.spec(task_id)
        self.base, self.bundle_error = None, None
        if aka.tasks[task_id]["schema"] == 2:
            self.ws, self.base, self.guard, self.bundle_error = aka.v2_workspaces(task_id, parent, files, self.spec)
        else:
            self.ws = aka.workspace(task_id, parent, files)
            self.guard = aka.snapshot(self.ws, task_spec=self.spec)
        # ROCR renumbers the one device it leaves visible to 0, so HIP/CUDA must index 0, not the physical GPU.
        self.env = {"ROCR_VISIBLE_DEVICES": gpu, "HIP_VISIBLE_DEVICES": "0", "CUDA_VISIBLE_DEVICES": "0"}
        self.manifest = None
        self.actions: list[dict] = []
        self.evidence: dict[tuple[str, str], tuple] = {}

    def run(self, role: str, action: str):
        phase = "candidate_evaluation" if role == "candidate" else "task_validation"
        if role == "candidate" and self.bundle_error:
            self.actions.append({"role": role, "action": action, "error": self.bundle_error})
            raise CandidateFault(f"{action}: {self.bundle_error}")
        workspace = self.base if self.base is not None and role != "candidate" else self.ws
        started = time.monotonic()
        try:
            executed = self.aka.run_action(self.spec, workspace, role=role, action=action, phase=phase,
                                           manifest=self.manifest, extra_env=self.env, logger=log)
        except self.aka.ExecError as exc:
            self.evidence[(role, action)] = exc.commands
            self.actions.append({"role": role, "action": action, "error": str(exc)[:500]})
            if role == "candidate":
                raise CandidateFault(f"{action}: {exc}") from exc
            raise
        self.evidence[(role, action)] = executed.commands
        try:
            self.aka.verify(self.guard, logger=log)
        except RuntimeError as exc:
            if role == "candidate":
                raise CandidateFault(f"{action}: harness guard: {exc}") from exc
            raise
        result = executed.result
        self.actions.append({"role": role, "action": action, "status": result.status,
                             "seconds": round(time.monotonic() - started, 1)})
        return result

    def validate(self) -> None:
        task = self.run("task", "validate-task")
        if not task.passed:
            raise RuntimeError(f"validate-task failed: {task.reason}")
        self.manifest = self.aka.protocol.CaseManifest.from_result(task)


def _number(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _worst_metrics(metrics) -> dict | None:
    """The worst value of each v3 comparison metric over a case's failed outputs (all outputs if none is marked
    failed); ``output`` names the output with the largest peak bound multiple."""
    outputs = [(name, value) for call in (metrics or {}).get("calls") or [] if isinstance(call, dict)
               for name, value in (call.get("outputs") or {}).items() if isinstance(value, dict)]
    chosen = [item for item in outputs if item[1].get("passed") is False] or outputs
    if not chosen:
        return None
    worst = max(chosen, key=lambda item: (_number(item[1].get("peak_bound_multiple")) or 0.0,
                                          _number(item[1].get("violation_fraction")) or 0.0))
    out: dict = {"output": worst[0]}
    for key, pick in (("violation_fraction", max), ("mismatched_elements", max), ("sqnr_db", min),
                      ("peak_bound_multiple", max), ("nonfinite_mismatches", max)):
        values = [v for v in (_number(o.get(key)) for _, o in chosen) if v is not None]
        if values:
            out[key] = pick(values)
    return out


def _case_lines(case: dict, lines: list[str]) -> list[str]:
    """The harness lines about this case's shape (v2 GEMM harnesses print ``(MxNxK)`` or ``m<M>_n<N>_k<K>``, the
    jagged BMM harness ``B=<groups>, total_M=<rows>``)."""
    params = case.get("params") or {}
    if all(key in params for key in ("m", "n", "k")):
        keys = (f"({params['m']}x{params['n']}x{params['k']})", f"m{params['m']}_n{params['n']}_k{params['k']}")
    elif isinstance(params.get("m_per_group"), list):
        keys = (f"B={len(params['m_per_group'])}, total_M={sum(params['m_per_group'])},",)
    else:
        return []
    return [line for line in lines if any(key in line for key in keys)]


def _failed_cases(result, lines: list[str] | None = None) -> list[dict]:
    rows = []
    for case in result.cases:
        if case.get("status") == "FAIL":
            meta = case.get("metadata") or {}
            row = {"case": case.get("test_case_id"), "kind": case.get("failure_kind"),
                   "detail": str(meta.get("error") or meta.get("reason") or case.get("reason") or meta)[:400]}
            matched = _case_lines(case, lines or [])
            if matched:
                row["detail"] = " | ".join(matched)[:600]
            worst = _worst_metrics(case.get("metrics"))
            if worst:
                row["metrics"] = worst
            rows.append(row)
    return rows


def _clip(text: str, limit: int) -> str:
    """``text`` cut to about ``limit`` characters, keeping its head and tail."""
    if len(text) <= limit:
        return text
    keep = max(0, limit - 40)
    head = keep // 2
    return f"{text[:head]}\n[... {len(text) - keep} chars omitted ...]\n{text[len(text) - (keep - head):]}"


def _tail(text: str, limit: int) -> str:
    return text if len(text) <= limit else "[...]" + text[len(text) - limit:]


def _failure_output(commands, reason: str) -> dict:
    """A v2 evaluator's own diagnostics for a failed candidate action: its per-shape result lines, the reason, and
    the tails of stdout (without the evidence line) and stderr; at most FAILURE_OUTPUT_CHARS in total."""
    stdout = "\n".join(line for c in commands for line in c.stdout.splitlines() if EVIDENCE_MARK not in line)
    stderr = "".join(c.stderr for c in commands)
    lines, used = [], 0
    for line in dict.fromkeys(s.strip() for s in stdout.splitlines() if DIAG_LINE.search(s)):
        line = line[:300]
        if used + len(line) > FAILURE_LINES_CHARS:
            lines.append("[more lines omitted]")
            break
        lines.append(line)
        used += len(line) + 1
    return {"lines": lines, "exception": reason[:1000], "stdout_tail": _tail(stdout.strip(), 2000),
            "stderr_tail": _tail(stderr.strip(), 2000)}


def _reason(result) -> str:
    return (result.reason or result.failure_kind or result.status or "")[:1500]


class Slots:
    """GPU slots handed out lowest priority number first, first come first served within a priority.

    With share > 1, a shared request (one whose verdict has no timing) may stack on a GPU already running fewer
    than `share` shared requests, but only when no exclusive request is ahead of it in the queue, so stacking never
    holds back a GPU an earlier timing request needs to drain. Exclusive requests always get an idle GPU to
    themselves, and an idle GPU goes only to the head of the queue."""

    def __init__(self, gpus: list[str], share: int = 1):
        self.gpus = list(dict.fromkeys(gpus))
        self.share = max(1, share)
        self.shared = {g: 0 for g in self.gpus}
        self.excl = {g: False for g in self.gpus}
        self.last = {g: float(i) - len(self.gpus) for i, g in enumerate(self.gpus)}
        self.waiting: list[tuple[int, int, bool]] = []
        self.cond = threading.Condition()
        self.tickets = itertools.count()

    def _pick(self, ticket: tuple[int, int, bool]) -> str | None:
        idle = [g for g in self.gpus if not self.excl[g] and self.shared[g] == 0]
        if idle and self.waiting[0] == ticket:
            return min(idle, key=self.last.__getitem__)
        if not ticket[2] or self.share == 1 or any(t < ticket and not t[2] for t in self.waiting):
            return None
        partial = [g for g in self.gpus if not self.excl[g] and 0 < self.shared[g] < self.share]
        return min(partial, key=lambda g: (self.shared[g], self.last[g])) if partial else None

    def get(self, priority: int, shared: bool = False) -> str:
        with self.cond:
            ticket = (priority, next(self.tickets), shared)
            heapq.heappush(self.waiting, ticket)
            while (gpu := self._pick(ticket)) is None:
                self.cond.wait()
            self.waiting.remove(ticket)
            heapq.heapify(self.waiting)
            if shared:
                self.shared[gpu] += 1
            else:
                self.excl[gpu] = True
            self.last[gpu] = time.monotonic()
            self.cond.notify_all()
            return gpu

    def put(self, gpu: str) -> None:
        with self.cond:
            if self.excl[gpu]:
                self.excl[gpu] = False
            else:
                self.shared[gpu] -= 1
            self.cond.notify_all()

    def counts(self) -> tuple[int, int]:
        with self.cond:
            return sum(1 for g in self.gpus if not self.excl[g] and self.shared[g] == 0), len(self.waiting)


def runner_call(run_dir: Path, request: dict, timeout: float) -> dict:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(timeout)
        conn.connect(str(run_dir / RUNNER_SOCKET))
        conn.sendall(json.dumps(request).encode() + b"\n")
        conn.shutdown(socket.SHUT_WR)
        data = b"".join(iter(lambda: conn.recv(1 << 16), b""))
    return json.loads(data)


class Executor:
    def __init__(self, aka: Aka, gpus: list[str], scratch: Path, run_dir: Path | None = None, gpu_share: int = 1):
        self.aka, self.gpus, self.scratch, self.run_dir = aka, gpus, scratch, run_dir
        self.slots = Slots(gpus, gpu_share)
        self.baseline_ok: dict[str, bool] = {}
        self.lock = threading.Lock()
        self.started = time.time()
        self.served = {"correctness": 0, "performance": 0, "grade": 0, "run": 0, "errors": 0}

    def _runner_state(self) -> str:
        if self.run_dir is None:
            return "disabled"
        try:
            return "ok" if runner_call(self.run_dir, {"ping": True}, 10).get("ok") else "bad reply"
        except (OSError, ValueError) as exc:
            return f"{type(exc).__name__}: {exc}"[:200]

    def health(self) -> dict:
        idle, queued = self.slots.counts()
        return {"ok": True, "executors": [{
            "executor": EXECUTOR, "workers": len(self.gpus), "healthy": len(self.gpus),
            "idle": idle, "queued": queued, "gpu_share": self.slots.share,
            "aka_commit": self.aka.commit, "task_version": self.aka.commit[:12],
            "tasks": sum(1 for t in self.aka.tasks.values() if t["world_size"] == 1),
            "roots": [{k: r[k] for k in ("schema", "commit", "tasks")} for r in self.aka.roots],
            "run": {"runner": self._runner_state(), "max_timeout_s": RUN_MAX_TIMEOUT_S,
                    "output_chars": RUN_OUTPUT_CHARS},
            "uptime_s": round(time.time() - self.started), "served": dict(self.served)}]}

    def _check_request(self, body: dict) -> tuple[str, dict[str, str]]:
        return self._check_task(body), decode_bundle(body.get("code"))

    def _check_task(self, body: dict) -> str:
        task_id, version = body.get("task_id"), str(body.get("task_version", ""))
        if task_id not in self.aka.tasks:
            raise Rejected(f"unknown task {task_id!r}")
        if self.aka.tasks[task_id]["world_size"] != 1:
            raise Rejected(f"{task_id} needs {self.aka.tasks[task_id]['world_size']} GPUs; single-GPU tasks only")
        commit = self.aka.tasks[task_id]["commit"]
        if not commit.startswith(version) or len(version) < 7:
            raise Rejected(f"task_version {version!r} does not match AKA {commit[:12]}")
        return task_id

    def run(self, body: dict) -> dict:
        """POST /run: ``cmd`` in a fresh copy of the task with ``files`` written in, on one GPU slot, in the
        no-network runner sidecar (see run-endpoint-api.md)."""
        if self.run_dir is None:
            raise Rejected("/run is not enabled on this executor")
        task_id = self._check_task(body)
        files, cmd, timeout = body.get("files") or {}, body.get("cmd"), body.get("timeout_s", RUN_DEFAULT_TIMEOUT_S)
        if not isinstance(files, dict) or len(files) > RUN_MAX_FILES:
            raise Rejected(f"files must be an object of at most {RUN_MAX_FILES} path: text entries")
        size = 0
        for path, text in files.items():
            parts = path.split("/") if isinstance(path, str) else [""]
            if not isinstance(text, str) or any(not FILE_NAME.match(p) for p in parts):
                raise Rejected(f"bad file path or content: {path!r}")
            size += len(text.encode())
        if size > MAX_BUNDLE_BYTES:
            raise Rejected(f"files over {MAX_BUNDLE_BYTES} bytes")
        if not isinstance(cmd, str) or not cmd.strip() or len(cmd) > RUN_MAX_CMD:
            raise Rejected(f"cmd must be a non-empty string of at most {RUN_MAX_CMD} characters")
        if _number(timeout) is None:
            raise Rejected("timeout_s must be a number")
        timeout = max(1.0, min(float(timeout), RUN_MAX_TIMEOUT_S))
        queued = time.monotonic()
        gpu = self.slots.get(PRIORITY["run"])
        queue_s = round(time.monotonic() - queued, 1)
        parent = Path(tempfile.mkdtemp(prefix="run-", dir=self.run_dir))
        try:
            ws = self.aka.run_workspace(task_id, parent, files)
            reply = runner_call(self.run_dir, {"workspace": str(ws), "gpu": gpu, "cmd": cmd, "timeout_s": timeout},
                                timeout + 120)
        finally:
            self.slots.put(gpu)
            shutil.rmtree(parent, ignore_errors=True)
        if "error" in reply:
            raise RuntimeError(f"runner: {reply['error']}")
        self.served["run"] += 1
        return {**reply, "queue_s": queue_s, "task_id": task_id, "gpu": gpu}

    def _session(self, task_id: str, files, fn, priority: int, shared: bool = False):
        gpu = self.slots.get(priority, shared)
        tmp = Path(tempfile.mkdtemp(prefix="akaf-", dir=self.scratch))
        try:
            session = Session(self.aka, task_id, gpu, tmp, files)
            session.validate()
            return fn(session)
        finally:
            self.slots.put(gpu)
            shutil.rmtree(tmp, ignore_errors=True)

    def _compile_and_correct(self, s: Session, out: dict) -> bool:
        try:
            compiled = s.run("candidate", "compile")
        except CandidateFault as exc:
            out.update(compiled=False, correct=False, passed=False, status="FAIL", stage="compile",
                       candidate_fault=True, reason=str(exc)[:1500])
            return False
        out["compiled"] = compiled.passed
        if not compiled.passed:
            out.update(correct=False, passed=False, status="FAIL", stage="compile", reason=_reason(compiled))
            return False
        v2 = s.aka.tasks[s.task_id]["schema"] == 2
        try:
            correct = s.run("candidate", "correctness")
        except CandidateFault as exc:
            out.update(correct=False, passed=False, status="FAIL", stage="correctness", candidate_fault=True,
                       reason=str(exc)[:1500])
            if v2 and ("candidate", "correctness") in s.evidence:
                out["failure_output"] = _failure_output(s.evidence[("candidate", "correctness")], str(exc))
            return False
        out.update(correct=correct.passed, passed=correct.passed, status=correct.status, stage="correctness")
        if not correct.passed:
            failure = _failure_output(s.evidence[("candidate", "correctness")], _reason(correct)) if v2 else None
            out.update(reason=_reason(correct),
                       failed_cases=_failed_cases(correct, failure["lines"] if failure else None)[:8])
            if failure:
                out["failure_output"] = failure
        out["cases"] = len(correct.cases)
        return correct.passed

    def _perf_process(self, s: Session, role: str, index: int, out: dict):
        """One fresh performance process, retried in place up to PERF_RETRIES times; None if every attempt failed
        (``perf_error`` and ``failed_cases`` then describe the last attempt)."""
        for attempt in range(PERF_RETRIES + 1):
            try:
                perf = s.run(role, "performance")
            except (CandidateFault, self.aka.ExecError) as exc:
                reason, cases = str(exc)[:1500], []
            else:
                if perf.passed:
                    return perf
                reason, cases = _reason(perf), _failed_cases(perf)[:8]
            out.setdefault("perf_retries", []).append({"process": index + 1, "role": role, "attempt": attempt,
                                                       "reason": reason[:300]})
        out.update(perf_error=f"{role} performance (process {index + 1}, {PERF_RETRIES + 1} attempts): {reason}",
                   failed_cases=cases)
        return None

    def _timed(self, s: Session, order: tuple[str, ...], out: dict) -> None:
        rounds = {"baseline": [], "candidate": []}
        for index, role in enumerate(order):
            perf = self._perf_process(s, role, index, out)
            if perf is None:
                out["method_consistent"] = None
                return
            rounds[role].append(self.aka.protocol.performance_cases(perf))
        base = self.aka.evaluator._mean_cases(rounds["baseline"])
        cand = self.aka.evaluator._mean_cases(rounds["candidate"])
        consistent, mismatches = self.aka.testcases.analyze_benchmark_method_consistency(base, cand, log)
        workloads, _ = self.aka.testcases.analyze_workload_consistency(base, cand, log)
        out.update(method_consistent=bool(consistent and workloads), method_mismatches=mismatches[:8],
                   per_case=[{"case": b.test_case_id, "baseline_ms": round(b.execution_time_ms, 5),
                              "candidate_ms": round(c.execution_time_ms, 5),
                              "speedup": round(b.execution_time_ms / c.execution_time_ms, 4)
                              if c.execution_time_ms > 0 else None}
                             for b, c in zip(base, cand)],
                   baseline_ms=sum(c.execution_time_ms for c in base) / len(base),
                   candidate_ms=sum(c.execution_time_ms for c in cand) / len(cand))
        if consistent and workloads:
            out["speedup_geomean"] = self.aka.testcases.calculate_average_speedup(
                base, cand, log, weights=s.spec.case_weights)

    def _baseline_verified(self, s: Session) -> bool:
        with self.lock:
            known = self.baseline_ok.get(s.task_id)
        if known is None:
            ok = s.run("baseline", "compile").passed and s.run("baseline", "correctness").passed
            with self.lock:
                self.baseline_ok[s.task_id] = known = ok
        return known

    def correctness(self, body: dict) -> dict:
        task_id, files = self._check_request(body)

        def fn(s):
            out = {"action": "correctness", "task_id": task_id}
            self._compile_and_correct(s, out)
            return out
        return self._finish("correctness", self._session(task_id, files, fn, PRIORITY["correctness"], shared=True))

    def performance(self, body: dict) -> dict:
        task_id, files = self._check_request(body)

        def fn(s):
            out = {"action": "performance", "task_id": task_id}
            if self._compile_and_correct(s, out):
                self._timed(s, CHECK_ORDER, out)
            return out
        return self._finish("performance", self._session(task_id, files, fn, PRIORITY["performance"]))

    def grade(self, body: dict) -> dict:
        task_id, files = self._check_request(body)

        def fn(s):
            out = {"action": "grade", "task_id": task_id, "audit": None}
            if not self._baseline_verified(s):
                return {**out, "status": "error", "error": "baseline failed correctness on this grader"}
            correct = self._compile_and_correct(s, out)
            out["audit"] = out.get("compiled", False)
            speedup = 0.0
            if correct:
                self._timed(s, self.aka.evaluator.evaluation_order(s.spec.contract), out)
                speedup = float(out.get("speedup_geomean") or 0.0)
            out["speedup"] = speedup
            out["score"] = self.aka.score.score(bool(out.get("compiled")), bool(correct), out.get("baseline_ms", 0.0),
                                                out.get("candidate_ms", 0.0), speedup,
                                                benchmark_method_consistent=out.get("method_consistent") is True)
            if "perf_error" not in out:
                out.setdefault("method_consistent", False)
            return out
        return self._finish("grade", self._session(task_id, files, fn, PRIORITY["grade"]))

    def _finish(self, kind: str, out: dict) -> dict:
        self.served[kind] += 1
        out["summary"] = summary_text(out)
        return out

    def qualify_v2(self, task_id: str) -> dict:
        """A schema-v2 task: validate-task, baseline compile and correctness and two baseline timing processes,
        then a full /grade of the kernel.py the task ships (a stub for a from-scratch task, which must come back
        as a failed verdict with score 0; the initial kernel for an implemented one, which must pass)."""
        info = self.aka.tasks[task_id]
        spec = self.aka.spec(task_id)
        implemented = spec.candidate.initial_state == "implemented"

        def fn(s):
            out = {"task_id": task_id, "schema": 2, "initial_state": spec.candidate.initial_state,
                   "baseline_kind": spec.baseline.kind}
            out["baseline_correct"] = s.run("baseline", "compile").passed and s.run("baseline", "correctness").passed
            if not out["baseline_correct"]:
                return out
            rounds = []
            for index in range(2):
                perf = self._perf_process(s, "baseline", index, out)
                if perf is None:
                    return out
                rounds.append(self.aka.protocol.performance_cases(perf))
            base = self.aka.evaluator._mean_cases(rounds)
            out.update(baseline_ms=sum(c.execution_time_ms for c in base) / len(base),
                       baseline_cases=[{"case": c.test_case_id, "ms": round(c.execution_time_ms, 5),
                                        "method": (c.metadata or {}).get("benchmark_method")} for c in base])
            return out
        try:
            out = {**self._session(task_id, None, fn, PRIORITY["qualify"]), "gpu_note": "single-GPU slot"}
        except Exception as exc:  # noqa: BLE001
            return {"task_id": task_id, "ok": False, "error": f"{type(exc).__name__}: {exc}"[:2000]}
        if "baseline_ms" not in out:
            return {**out, "ok": False}
        code = BUNDLE_HEADER + json.dumps({"entry": "kernel.py",
                                           "files": {"kernel.py": (info["dir"] / "kernel.py").read_text()}})
        started = time.monotonic()
        try:
            graded = self.grade({"task_id": task_id, "task_version": info["commit"], "code": code})
        except Exception as exc:  # noqa: BLE001
            graded = {"status": "error", "error": f"{type(exc).__name__}: {exc}"[:2000]}
        out["grade_s"] = round(time.monotonic() - started, 1)
        out["grade"] = {k: graded.get(k) for k in ("status", "compiled", "correct", "stage", "candidate_fault",
                                                   "speedup", "score", "method_consistent", "perf_error", "reason",
                                                   "error") if k in graded}
        if graded.get("status") == "error":
            out["ok"] = False
        elif implemented:
            out["ok"] = bool(graded.get("correct")) and graded.get("method_consistent") is True
        else:
            out["ok"] = not graded.get("correct") and graded.get("score") == 0.0
        return out

    def qualify(self, task_id: str) -> dict:
        """The task's own baseline, untouched, through compile, correctness and a B C C B timing (the candidate
        is the baseline copy AKA renders): proves the evaluator, the runtime and the baseline on this GPU."""
        if self.aka.tasks[task_id]["schema"] == 2:
            return self.qualify_v2(task_id)

        def fn(s):
            out = {"task_id": task_id}
            base_ok = s.run("baseline", "compile").passed and s.run("baseline", "correctness").passed
            out["baseline_correct"] = base_ok
            if base_ok and self._compile_and_correct(s, out):
                self._timed(s, CHECK_ORDER, out)
            out["ok"] = bool(base_ok and out.get("correct") and out.get("speedup_geomean"))
            return out
        try:
            return {**self._session(task_id, None, fn, PRIORITY["qualify"]), "gpu_note": "single-GPU slot"}
        except Exception as exc:  # noqa: BLE001
            return {"task_id": task_id, "ok": False, "error": f"{type(exc).__name__}: {exc}"[:2000]}


def summary_text(out: dict) -> str:
    """What the agent sees for a check (the harness shows ``summary`` verbatim, capped)."""
    lines = []
    if out.get("status") == "error":
        return json.dumps({"status": "error", "error": out.get("error")})
    if not out.get("compiled"):
        lines.append(f"compile: FAIL\n{out.get('reason', '')}")
    else:
        verdict = "PASS" if out.get("correct") else "FAIL"
        lines.append(f"correctness: {verdict} ({out.get('cases', '?')} cases)")
        if not out.get("correct"):
            lines.append(out.get("reason", ""))
            for case in out.get("failed_cases", []):
                metrics = "".join(f" {k}={v:.4g}" if isinstance(v, float) else f" {k}={v}"
                                  for k, v in (case.get("metrics") or {}).items())
                lines.append(f"  {case['case']}: {case['kind']}: {case['detail']}"
                             + (f" [worst:{metrics}]" if metrics else ""))
            failure = out.get("failure_output")
            if failure:
                shown = "\n".join(lines)
                if failure["lines"]:
                    lines.append("evaluator output lines:\n" + "\n".join(f"  {line}" for line in failure["lines"]))
                if failure["exception"] and failure["exception"] not in shown:
                    lines.append(f"exception: {failure['exception']}")
                rest = "\n".join(line for line in failure["stdout_tail"].splitlines()
                                 if line.strip() not in failure["lines"])
                if rest.strip():
                    lines.append(f"stdout (tail):\n{rest}")
                if failure["stderr_tail"]:
                    lines.append(f"stderr (tail):\n{failure['stderr_tail']}")
    if out.get("action") in ("performance", "grade") and out.get("correct"):
        if out.get("perf_error"):
            lines.append(f"performance: FAIL: {out['perf_error']}")
        elif out.get("speedup_geomean") is None:
            lines.append(f"performance: timing methods or workloads differ from the baseline "
                         f"({out.get('method_mismatches')}); no speedup")
        else:
            lines.append(f"performance: geomean speedup {out['speedup_geomean']:.3f}x vs the FlyDSL baseline")
            for row in out.get("per_case", [])[:24]:
                lines.append(f"  {row['case']}: baseline {row['baseline_ms']:.4f} ms, yours "
                             f"{row['candidate_ms']:.4f} ms ({row['speedup']}x)")
    text = "\n".join(line for line in lines if line)
    return text if len(text) <= SUMMARY_CHARS else text[:SUMMARY_CHARS - 12] + "\n[truncated]"


class _Capture(threading.Thread):
    """Drains one pipe, keeping its first and last CAPTURE_BYTES bytes and the total length."""
    CAPTURE_BYTES = 64 * 1024

    def __init__(self, pipe):
        super().__init__(daemon=True)
        self.pipe, self.head, self.tail, self.total = pipe, bytearray(), bytearray(), 0

    def run(self):
        for chunk in iter(lambda: self.pipe.read1(1 << 16), b""):
            self.total += len(chunk)
            room = max(0, self.CAPTURE_BYTES - len(self.head))
            self.head += chunk[:room]
            if len(chunk) > room:
                self.tail = (self.tail + chunk[room:])[-self.CAPTURE_BYTES:]

    def text(self) -> tuple[str, int]:
        head = self.head.decode(errors="replace")
        if self.total <= len(self.head) + len(self.tail):
            text = head + self.tail.decode(errors="replace")
            return text, len(text)
        omitted = self.total - len(self.head) - len(self.tail)
        return f"{head}\n[... {omitted} bytes omitted ...]\n{self.tail.decode(errors='replace')}", self.total


def _uid_pids(uid: int) -> list[int]:
    pids = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            status = Path(f"/proc/{entry}/status").read_text()
        except OSError:
            continue
        fields = dict(line.split(":", 1) for line in status.splitlines() if ":" in line)
        if fields.get("Uid", "").split()[:1] == [str(uid)] and not fields.get("State", "").strip().startswith("Z"):
            pids.append(int(entry))
    return pids


def _kill_uid(uid: int) -> int:
    """SIGKILL every process of ``uid`` (kill(-1) from a child running as that uid reaches all of them, including
    ones that left the process group); returns how many were still alive at the first check."""
    first = None
    for _ in range(50):
        alive = _uid_pids(uid)
        first = len(alive) if first is None else first
        if not alive:
            break
        pid = os.fork()
        if pid == 0:
            try:
                os.setgid(uid)
                os.setuid(uid)
                os.kill(-1, signal.SIGKILL)
            finally:
                os._exit(0)
        os.waitpid(pid, 0)
        time.sleep(0.1)
    return first or 0


class Runner:
    """The /run side of a node: runs in its own container without network or token, takes requests on a unix
    socket only root can open, and runs each command as a fresh uid from RUN_UIDS in a workspace under run_dir."""

    def __init__(self, run_dir: Path):
        self.run_dir = run_dir.resolve()
        self.uids: queue.Queue[int] = queue.Queue()
        for uid in RUN_UIDS:
            self.uids.put(uid)
        devices = [Path("/dev/kfd"), *Path("/dev/dri").glob("renderD*")]
        self.groups = sorted({os.stat(d).st_gid for d in devices if d.exists()})
        for uid in RUN_UIDS:
            _kill_uid(uid)

    def handle(self, request: dict) -> dict:
        if request.get("ping"):
            return {"ok": True, "groups": self.groups}
        ws = Path(request["workspace"]).resolve()
        if self.run_dir not in ws.parents or not ws.is_dir():
            return {"error": f"workspace {ws} is not under {self.run_dir}"}
        uid = self.uids.get()
        try:
            return self._run(ws, uid, str(request["gpu"]), str(request["cmd"]), float(request["timeout_s"]))
        finally:
            _kill_uid(uid)
            for shared in ("/tmp", "/var/tmp", "/dev/shm"):
                for entry in Path(shared).glob("*") if Path(shared).is_dir() else []:
                    try:
                        if entry.lstat().st_uid == uid:
                            shutil.rmtree(entry) if entry.is_dir() and not entry.is_symlink() else entry.unlink()
                    except OSError:
                        pass
            self.uids.put(uid)

    def _run(self, ws: Path, uid: int, gpu: str, cmd: str, timeout: float) -> dict:
        home, tmp = ws / ".home", ws / ".tmp"
        home.mkdir(exist_ok=True)
        tmp.mkdir(exist_ok=True)
        os.chmod(ws.parent, 0o711)
        for root, dirs, files in os.walk(ws):
            for name in [root, *(os.path.join(root, n) for n in dirs + files)]:
                os.lchown(name, uid, uid)
        os.chmod(ws, 0o700)
        env = {**os.environ, "HOME": str(home), "TMPDIR": str(tmp), "USER": f"run{uid}",
               "ROCR_VISIBLE_DEVICES": gpu, "HIP_VISIBLE_DEVICES": "0", "CUDA_VISIBLE_DEVICES": "0"}
        groups = self.groups

        def demote():
            os.setgroups(groups)
            os.setgid(uid)
            os.setuid(uid)
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

        started = time.monotonic()
        proc = subprocess.Popen(["bash", "-c", cmd], cwd=ws, env=env, stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, preexec_fn=demote,
                                start_new_session=True)
        captures = [_Capture(proc.stdout), _Capture(proc.stderr)]
        for capture in captures:
            capture.start()
        timed_out = False
        try:
            code = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(proc.pid, signal.SIGKILL)
            code = proc.wait()
        wall = round(time.monotonic() - started, 2)
        leftover = _kill_uid(uid)
        for capture in captures:
            capture.join(timeout=30)
        (out, out_chars), (err, err_chars) = (c.text() for c in captures)
        if timed_out:
            err += f"\n[killed after {timeout:.0f}s]"
        half = RUN_OUTPUT_CHARS // 2
        out_cap = max(half, RUN_OUTPUT_CHARS - min(len(err), half))
        err_cap = RUN_OUTPUT_CHARS - min(len(out), out_cap)
        return {"exit_code": code, "stdout": _clip(out, out_cap), "stderr": _clip(err, err_cap), "wall_s": wall,
                "timed_out": timed_out, "truncated": len(out) > out_cap or len(err) > err_cap,
                "stdout_chars": out_chars, "stderr_chars": err_chars, "killed_leftover": leftover}


def serve_runner(run_dir: Path) -> None:
    runner = Runner(run_dir)
    path = run_dir / RUNNER_SOCKET
    for stale in run_dir.iterdir():
        shutil.rmtree(stale) if stale.is_dir() and not stale.is_symlink() else stale.unlink()

    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            try:
                reply = runner.handle(json.loads(self.rfile.readline()))
            except Exception as exc:  # noqa: BLE001
                log.error("runner failed: %s", traceback.format_exc()[-2000:])
                reply = {"error": f"{type(exc).__name__}: {exc}"[:500]}
            if "exit_code" in reply:
                log.info("run exit=%s wall=%ss timed_out=%s out=%s err=%s leftover=%s", reply["exit_code"],
                         reply["wall_s"], reply["timed_out"], reply["stdout_chars"], reply["stderr_chars"],
                         reply["killed_leftover"])
            self.wfile.write(json.dumps(reply).encode())

    os.chmod(run_dir, 0o711)
    old = os.umask(0o077)
    server = socketserver.ThreadingUnixStreamServer(str(path), Handler)
    os.umask(old)
    os.chmod(path, 0o600)
    log.info("runner on %s, device groups %s, uids %d-%d", path, runner.groups, RUN_UIDS[0], RUN_UIDS[-1])
    server.serve_forever()


def make_handler(executor: Executor, token: str, pool: ThreadPoolExecutor):
    routes = {"/tool/correctness": executor.correctness, "/tool/performance": executor.performance,
              "/grade": executor.grade, "/run": executor.run}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            log.info("%s %s", self.address_string(), fmt % args)

        def _send(self, status: int, body: dict) -> None:
            data = json.dumps(body, allow_nan=False, default=str).encode()
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _authorized(self) -> bool:
            given = self.headers.get("authorization", "")
            return hmac.compare_digest(given.encode(), f"Bearer {token}".encode())

        def do_GET(self):  # noqa: N802
            if not self._authorized():
                return self._send(401, {"error": "unauthorized"})
            if self.path == "/health":
                return self._send(200, executor.health())
            return self._send(404, {"error": "not found"})

        def do_POST(self):  # noqa: N802
            if not self._authorized():
                return self._send(401, {"error": "unauthorized"})
            length = int(self.headers.get("content-length") or 0)
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
            except ValueError:
                return self._send(400, {"error": "body is not JSON"})
            if self.path == "/tool/counters":
                return self._send(501, {"error": "counters are not offered by aka_flydsl"})
            route = routes.get(self.path)
            if route is None:
                return self._send(404, {"error": "not found"})
            started = time.time()
            try:
                out = pool.submit(route, body).result()
            except Rejected as exc:
                return self._send(400, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                executor.served["errors"] += 1
                log.error("%s %s failed: %s", self.path, body.get("episode"), traceback.format_exc()[-2000:])
                return self._send(200, {"status": "error", "error": f"{type(exc).__name__}: {exc}"[:500]})
            out.update(episode=body.get("episode"), seq=body.get("seq"), grader_s=round(time.time() - started, 1))
            if self.path == "/run":
                log.info("/run %s %s: exit=%s wall=%ss queue=%ss timed_out=%s gpu=%s", body.get("episode"),
                         body.get("task_id"), out.get("exit_code"), out.get("wall_s"), out.get("queue_s"),
                         out.get("timed_out"), out.get("gpu"))
                return self._send(200, out)
            detail = ""
            if self.path == "/grade":
                detail = " " + json.dumps(
                    {k: out.get(k) for k in ("score", "method_consistent", "perf_error", "failed_cases",
                                             "method_mismatches", "perf_retries", "candidate_fault", "reason")},
                    default=str)[:6000]
            log.info("%s %s %s: compiled=%s correct=%s speedup=%s in %.0fs%s", self.path, body.get("episode"),
                     body.get("task_id"), out.get("compiled"), out.get("correct"),
                     out.get("speedup_geomean", out.get("speedup")), out["grader_s"], detail)
            return self._send(200, out)

    return Handler


class Route:
    """The eval route: one URL in front of several aka_flydsl nodes. A request goes to the node with the most
    idle GPU slots (by in-flight count against its worker count); /health lists every node's executor entry.

    /grade is idempotent per (episode, task_id, task_version, sha256 of code): a request whose grade is still running
    waits for that grade, and one whose grade finished with a score less than GRADE_KEEP_S ago gets the same reply,
    instead of starting another full grade on another GPU. A grade that ended without a score is forgotten, so its
    retry runs again. The record lives in this process only."""
    DOWN_S = 60
    GRADE_KEEP_S = 3 * 3600

    def __init__(self, upstreams: list[str], token: str, upstreams_file: Path | None = None):
        self.upstreams, self.token = [u.rstrip("/") for u in upstreams], token
        self.inflight = {u: 0 for u in self.upstreams}
        self.workers = {u: 8 for u in self.upstreams}
        self.lock = threading.Lock()
        self.down: dict[str, float] = {}
        self.grades: dict[tuple, dict] = {}
        self.active = 0
        self.upstreams_file, self.upstreams_mtime = upstreams_file, None
        self._refresh()

    def _refresh(self) -> None:
        """Nodes can join or leave without a restart: the upstreams file (one URL per line) is re-read when it
        changes; requests already in flight keep their node."""
        if self.upstreams_file is None:
            return
        try:
            mtime = self.upstreams_file.stat().st_mtime
            if mtime == self.upstreams_mtime:
                return
            found = [u.strip().rstrip("/") for u in self.upstreams_file.read_text().splitlines() if u.strip()]
        except OSError as exc:
            log.error("upstreams file %s: %s", self.upstreams_file, exc)
            return
        with self.lock:
            self.upstreams_mtime = mtime
            if found != self.upstreams:
                self.upstreams = found
                for u in found:
                    self.inflight.setdefault(u, 0)
                    self.workers.setdefault(u, 8)
                log.info("route upstreams now %s", found)

    def _call(self, url: str, body: bytes | None, timeout: float) -> tuple[int, bytes]:
        import urllib.error  # noqa: PLC0415
        import urllib.request  # noqa: PLC0415

        request = urllib.request.Request(url, data=body, method="POST" if body is not None else "GET",
                                         headers={"authorization": f"Bearer {self.token}",
                                                  "content-type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as reply:
                return reply.status, reply.read()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read()

    def health(self) -> dict:
        self._refresh()
        entries = []
        for upstream in list(self.upstreams):
            try:
                status, body = self._call(f"{upstream}/health", None, 15)
                found = json.loads(body).get("executors") or [] if status == 200 else []
            except (OSError, ValueError) as exc:
                found, status = [], f"{type(exc).__name__}"
            if not found:
                found = [{"executor": EXECUTOR, "workers": self.workers[upstream], "healthy": 0, "error": status}]
            for entry in found:
                entry["upstream"] = upstream
                if entry.get("healthy") == entry.get("workers"):
                    self.workers[upstream] = int(entry.get("workers") or 8)
            entries.extend(found)
        # Top-level GPU counts, the fields the hip_cc agent's healthy-floor breaker reads.
        return {"ok": bool(entries) and all(e.get("healthy") == e.get("workers") for e in entries),
                "workers": sum(int(e.get("workers") or 0) for e in entries),
                "healthy": sum(int(e.get("healthy") or 0) for e in entries),
                "gpu_share": max((int(e.get("gpu_share") or 1) for e in entries), default=1), "executors": entries}

    def forward(self, path: str, body: bytes) -> tuple[int, bytes]:
        """A node that refuses or cannot be reached is skipped for DOWN_S and the request goes to another node; a
        failure after the request was delivered is returned as an error, never retried."""
        import urllib.error  # noqa: PLC0415

        self._refresh()
        tried: set[str] = set()
        while True:
            with self.lock:
                now = time.monotonic()
                live = [u for u in self.upstreams if u not in tried and self.down.get(u, 0) <= now]
                if not live:
                    return 200, json.dumps({"status": "error", "error": "no reachable aka_flydsl node"}).encode()
                upstream = max(live, key=lambda u: self.workers[u] - self.inflight[u])
                self.inflight[upstream] += 1
            try:
                return self._call(f"{upstream}{path}", body, 3 * 3600)
            except urllib.error.URLError as exc:
                log.error("route: %s unreachable (%s); marked down for %ds", upstream, exc.reason, self.DOWN_S)
                with self.lock:
                    self.down[upstream] = time.monotonic() + self.DOWN_S
                tried.add(upstream)
            except OSError as exc:
                return 200, json.dumps({"status": "error", "error": f"upstream {upstream}: {exc}"[:500]}).encode()
            finally:
                with self.lock:
                    self.inflight[upstream] -= 1

    def grade(self, body: bytes) -> tuple[int, bytes]:
        try:
            request = json.loads(body)
            key = (request["episode"], request.get("task_id"), str(request.get("task_version")),
                   hashlib.sha256(str(request["code"]).encode()).hexdigest())
        except (ValueError, KeyError, TypeError):
            return self.forward("/grade", body)
        with self.lock:
            now = time.monotonic()
            for old in [k for k, g in self.grades.items() if g["done"] and now - g["done"] > self.GRADE_KEEP_S]:
                del self.grades[old]
            entry = self.grades.get(key)
            owner = entry is None
            if owner:
                entry = self.grades[key] = {"event": threading.Event(), "reply": None, "done": None}
        if not owner:
            log.info("route /grade %s joins its %s grade", key[0], "finished" if entry["done"] else "running")
            entry["event"].wait()
            return entry["reply"]
        reply = (200, json.dumps({"status": "error", "error": "route: grade failed"}).encode())
        try:
            reply = self.forward("/grade", body)
        finally:
            with self.lock:
                entry["reply"], entry["done"] = reply, time.monotonic()
                if not (reply[0] == 200 and _scored(reply[1])):
                    self.grades.pop(key, None)
            entry["event"].set()
        return reply


def _scored(body: bytes) -> bool:
    try:
        score = json.loads(body).get("score")
    except (ValueError, AttributeError):
        return False
    return isinstance(score, (int, float)) and not isinstance(score, bool)


def make_route_handler(route: Route, token: str):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            log.info("route %s %s", self.address_string(), fmt % args)

        def _send(self, status: int, data: bytes) -> None:
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _authorized(self) -> bool:
            return hmac.compare_digest(self.headers.get("authorization", "").encode(), f"Bearer {token}".encode())

        def do_GET(self):  # noqa: N802
            if not self._authorized():
                return self._send(401, b'{"error": "unauthorized"}')
            if self.path != "/health":
                return self._send(404, b'{"error": "not found"}')
            return self._send(200, json.dumps(route.health()).encode())

        def do_POST(self):  # noqa: N802
            if not self._authorized():
                return self._send(401, b'{"error": "unauthorized"}')
            body = self.rfile.read(int(self.headers.get("content-length") or 0))
            with route.lock:
                route.active += 1
            try:
                reply = route.grade(body) if self.path == "/grade" else route.forward(self.path, body)
            finally:
                with route.lock:
                    route.active -= 1
            return self._send(*reply)

    return Handler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    r = sub.add_parser("route")
    r.add_argument("--host", default="0.0.0.0")
    r.add_argument("--port", type=int, required=True)
    r.add_argument("--token-file", required=True)
    r.add_argument("--upstreams", default="", help="comma-separated http://node:port of aka_flydsl serve")
    r.add_argument("--upstreams-file", type=Path, help="one upstream URL per line, re-read when it changes")
    rn = sub.add_parser("runner")
    rn.add_argument("--run-dir", required=True, type=Path)
    for name in ("serve", "qualify"):
        p = sub.add_parser(name)
        p.add_argument("--aka", required=True, type=Path)
        p.add_argument("--v2-root", type=Path, action="append", default=[],
                       help="an extra root of schema-v2 task packages (tasks/<group>/<name>/config.yaml)")
        p.add_argument("--gpus", default=os.environ.get("AKAF_GPUS", "0,1,2,3,4,5,6,7"))
        p.add_argument("--gpu-share", type=int, default=1,
                       help="correctness checks (no timing) allowed at once per GPU; timed work always runs alone")
        p.add_argument("--scratch", type=Path, default=Path(os.environ.get("TMPDIR", "/tmp")))
        if name == "serve":
            p.add_argument("--host", default="0.0.0.0")
            p.add_argument("--port", type=int, default=18300)
            p.add_argument("--token-file", required=True)
            p.add_argument("--run-dir", type=Path, help="directory shared with the runner sidecar; enables /run")
        else:
            p.add_argument("--out", required=True, type=Path)
            p.add_argument("--tasks", nargs="*")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.mode == "route":
        token = Path(args.token_file).read_text().strip()
        route = Route([u for u in args.upstreams.split(",") if u], token, args.upstreams_file)
        if not route.upstreams and args.upstreams_file is None:
            parser.error("no upstreams (--upstreams or --upstreams-file)")
        server = ThreadingHTTPServer((args.host, args.port), make_route_handler(route, token))
        # SIGTERM stops accepting (a new route can bind the port at once) and exits once in-flight requests have
        # been answered; request threads are daemons, so returning earlier would drop running grades.
        signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=server.shutdown, daemon=True).start())
        log.info("route on %s:%d -> %s", args.host, args.port, route.upstreams)
        server.serve_forever()
        server.socket.close()
        log.info("route: stopped accepting; draining %d in-flight requests", route.active)
        while route.active:
            time.sleep(1)
        log.info("route: drained")
        return 0
    if args.mode == "runner":
        serve_runner(args.run_dir)
        return 0
    aka = Aka(args.aka, args.v2_root)
    gpus = [g for g in args.gpus.split(",") if g]
    executor = Executor(aka, gpus, args.scratch, getattr(args, "run_dir", None), args.gpu_share)
    if args.mode == "qualify":
        tasks = args.tasks or sorted(t for t, info in aka.tasks.items() if info["world_size"] == 1)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(len(gpus)) as pool, args.out.open("a") as handle:
            for row in pool.map(executor.qualify, tasks):
                row.update(aka_commit=aka.commit, finished=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
                handle.write(json.dumps(row, default=str) + "\n")
                handle.flush()
                log.info("qualify %s: ok=%s speedup=%s baseline_ms=%s grade_s=%s %s", row["task_id"], row.get("ok"),
                         row.get("speedup_geomean"), row.get("baseline_ms"), row.get("grade_s"),
                         row.get("error") or row.get("reason") or "")
        return 0
    token = Path(args.token_file).read_text().strip()
    pool = ThreadPoolExecutor(max_workers=len(gpus) * 8)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(executor, token, pool))
    log.info("%s on %s:%d, %d GPU workers, AKA %s, %d single-GPU tasks", EXECUTOR, args.host, args.port, len(gpus),
             aka.commit[:12], executor.health()["executors"][0]["tasks"])
    for extra in aka.roots[1:]:
        log.info("v2 root %s at %s: %d tasks", extra["root"], extra["commit"], extra["tasks"])
    server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
