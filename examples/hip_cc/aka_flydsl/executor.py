"""aka_flydsl: the Crusoe MI355X grader for AKA schema-v3 FlyDSL tasks (single-GPU scenarios).

Speaks the protocol the hip_cc harness already uses with ``aka_hip``:

    GET  /health                          {"ok", "executors": [{"executor": "aka_flydsl", "workers", "healthy", ...}]}
    POST /tool/correctness                {episode, seq, task_id, task_version, code} -> verdict
    POST /tool/performance                same -> MI355X timing against the FlyDSL baseline, speedup_geomean
    POST /tool/counters                   501 (not offered)
    POST /grade                           {episode, task_id, task_version, code} -> {compiled, correct, audit,
                                          method_consistent, speedup, score}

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

Run from an AgentKernelArena checkout at the pinned commit, inside AKA's MI355X runtime image:

    PYTHONPATH=$AKA python3 executor.py serve --aka $AKA --port 18300 --token-file T --gpus 0,1,2,3,4,5,6,7
    PYTHONPATH=$AKA python3 executor.py qualify --aka $AKA --out qual.jsonl --gpus 0,...,7 [--tasks ...]
    python3 executor.py route --port 18370 --token-file T --upstreams http://n1:18300,http://n2:18300,...
"""

from __future__ import annotations

import argparse
import hmac
import json
import logging
import os
import queue
import re
import shutil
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
SUMMARY_CHARS = 3500
log = logging.getLogger(EXECUTOR)


class Rejected(ValueError):
    """A request the executor will not run (HTTP 400): never a verdict on the kernel."""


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


class Aka:
    """The pinned AgentKernelArena checkout: task discovery, workspaces and actions."""

    def __init__(self, root: Path):
        self.root = Path(root).resolve(strict=True)
        sys.path.insert(0, str(self.root))
        from src import evaluator, score, task_contract, task_execution, task_protocol, task_spec, testcases  # noqa
        from src.harness_guard import snapshot_workspace_harness, verify_workspace_harness  # noqa: PLC0415

        self.evaluator, self.score, self.tc = evaluator, score, task_contract
        self.run_action, self.ExecError = task_execution.run_action, task_execution.TaskExecutionError
        self.protocol, self.task_spec, self.testcases = task_protocol, task_spec, testcases
        self.snapshot, self.verify = snapshot_workspace_harness, verify_workspace_harness
        self.commit = subprocess.run(["git", "-C", str(self.root), "rev-parse", "HEAD"], capture_output=True,
                                     text=True).stdout.strip()
        if not self.commit and (self.root / "AKA_COMMIT").is_file():
            self.commit = (self.root / "AKA_COMMIT").read_text().split()[0]
        if len(self.commit) < 12:
            raise RuntimeError(f"cannot tell the AKA commit of {self.root}")
        self.tasks = self._discover()

    def _discover(self) -> dict[str, dict]:
        import yaml  # noqa: PLC0415

        found = {}
        for task_file in sorted((self.root / "tasks").glob("flydsl/*/*/*/task.yaml")):
            task_id = task_file.parent.relative_to(self.root / "tasks").as_posix()
            raw = yaml.safe_load(task_file.read_text())
            found[task_id] = {"dir": task_file.parent,
                              "world_size": int((raw.get("distributed") or {}).get("world_size", 1))}
        return found

    def spec(self, task_id: str):
        return self.task_spec.load_task_spec(self.tasks[task_id]["dir"] / "task.yaml", task_id=task_id,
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


def slot_env(gpu: str) -> dict[str, str]:
    """Pin a process to physical GPU ``gpu``. HIP_VISIBLE_DEVICES and CUDA_VISIBLE_DEVICES index into the devices
    ROCR_VISIBLE_DEVICES leaves visible, so after ROCR selects one GPU the other two must name index 0."""
    return {"ROCR_VISIBLE_DEVICES": gpu, "HIP_VISIBLE_DEVICES": "0", "CUDA_VISIBLE_DEVICES": "0"}


class Session:
    """One request's workspace and GPU: runs actions and keeps their evidence for the reply."""

    def __init__(self, aka: Aka, task_id: str, gpu: str, parent: Path, files: dict[str, str] | None):
        self.aka, self.task_id, self.gpu = aka, task_id, gpu
        self.spec = aka.spec(task_id)
        self.ws = aka.workspace(task_id, parent, files)
        self.guard = aka.snapshot(self.ws, task_spec=self.spec)
        self.env = slot_env(gpu)
        self.manifest = None
        self.actions: list[dict] = []

    def run(self, role: str, action: str):
        phase = "candidate_evaluation" if role == "candidate" else "task_validation"
        started = time.monotonic()
        try:
            executed = self.aka.run_action(self.spec, self.ws, role=role, action=action, phase=phase,
                                           manifest=self.manifest, extra_env=self.env, logger=log)
        except self.aka.ExecError as exc:
            self.actions.append({"role": role, "action": action, "error": str(exc)[:500]})
            raise
        self.aka.verify(self.guard, logger=log)
        result = executed.result
        self.actions.append({"role": role, "action": action, "status": result.status,
                             "seconds": round(time.monotonic() - started, 1)})
        return result

    def validate(self) -> None:
        task = self.run("task", "validate-task")
        if not task.passed:
            raise RuntimeError(f"validate-task failed: {task.reason}")
        self.manifest = self.aka.protocol.CaseManifest.from_result(task)


def _failed_cases(result) -> list[dict]:
    rows = []
    for case in result.cases:
        if case.get("status") == "FAIL":
            meta = case.get("metadata") or {}
            rows.append({"case": case.get("test_case_id"), "kind": case.get("failure_kind"),
                         "detail": str(meta.get("error") or meta.get("reason") or meta)[:400]})
    return rows


def _reason(result) -> str:
    return (result.reason or result.failure_kind or result.status or "")[:1500]


class Executor:
    def __init__(self, aka: Aka, gpus: list[str], scratch: Path):
        self.aka, self.gpus, self.scratch = aka, gpus, scratch
        self.slots: queue.Queue[str] = queue.Queue()
        for gpu in gpus:
            self.slots.put(gpu)
        self.baseline_ok: dict[str, bool] = {}
        self.lock = threading.Lock()
        self.started = time.time()
        self.served = {"correctness": 0, "performance": 0, "grade": 0, "errors": 0}

    def health(self) -> dict:
        return {"ok": True, "executors": [{
            "executor": EXECUTOR, "workers": len(self.gpus), "healthy": len(self.gpus),
            "idle": self.slots.qsize(), "aka_commit": self.aka.commit, "task_version": self.aka.commit[:12],
            "tasks": sum(1 for t in self.aka.tasks.values() if t["world_size"] == 1),
            "uptime_s": round(time.time() - self.started), "served": dict(self.served)}]}

    def _check_request(self, body: dict) -> tuple[str, dict[str, str]]:
        task_id, version = body.get("task_id"), str(body.get("task_version", ""))
        if task_id not in self.aka.tasks:
            raise Rejected(f"unknown task {task_id!r}")
        if self.aka.tasks[task_id]["world_size"] != 1:
            raise Rejected(f"{task_id} needs {self.aka.tasks[task_id]['world_size']} GPUs; single-GPU tasks only")
        if not self.aka.commit.startswith(version) or len(version) < 7:
            raise Rejected(f"task_version {version!r} does not match AKA {self.aka.commit[:12]}")
        return task_id, decode_bundle(body.get("code"))

    def _session(self, task_id: str, files, fn):
        gpu = self.slots.get()
        tmp = Path(tempfile.mkdtemp(prefix="akaf-", dir=self.scratch))
        try:
            session = Session(self.aka, task_id, gpu, tmp, files)
            session.validate()
            return fn(session)
        finally:
            self.slots.put(gpu)
            shutil.rmtree(tmp, ignore_errors=True)

    def _compile_and_correct(self, s: Session, out: dict) -> bool:
        compiled = s.run("candidate", "compile")
        out["compiled"] = compiled.passed
        if not compiled.passed:
            out.update(correct=False, passed=False, status="FAIL", stage="compile", reason=_reason(compiled))
            return False
        correct = s.run("candidate", "correctness")
        out.update(correct=correct.passed, passed=correct.passed, status=correct.status, stage="correctness")
        if not correct.passed:
            out.update(reason=_reason(correct), failed_cases=_failed_cases(correct)[:8])
        out["cases"] = len(correct.cases)
        return correct.passed

    def _timed(self, s: Session, order: tuple[str, ...], out: dict) -> None:
        rounds = {"baseline": [], "candidate": []}
        for role in order:
            perf = s.run(role, "performance")
            if not perf.passed:
                out.update(perf_error=f"{role} performance: {_reason(perf)}", failed_cases=_failed_cases(perf)[:8])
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
        return self._finish("correctness", self._session(task_id, files, fn))

    def performance(self, body: dict) -> dict:
        task_id, files = self._check_request(body)

        def fn(s):
            out = {"action": "performance", "task_id": task_id}
            if self._compile_and_correct(s, out):
                self._timed(s, CHECK_ORDER, out)
            return out
        return self._finish("performance", self._session(task_id, files, fn))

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
            out.setdefault("method_consistent", False)
            return out
        return self._finish("grade", self._session(task_id, files, fn))

    def _finish(self, kind: str, out: dict) -> dict:
        self.served[kind] += 1
        out["summary"] = summary_text(out)
        return out

    def qualify(self, task_id: str) -> dict:
        """The task's own baseline, untouched, through compile, correctness and a B C C B timing (the candidate
        is the baseline copy AKA renders): proves the evaluator, the runtime and the baseline on this GPU."""
        def fn(s):
            out = {"task_id": task_id}
            base_ok = s.run("baseline", "compile").passed and s.run("baseline", "correctness").passed
            out["baseline_correct"] = base_ok
            if base_ok and self._compile_and_correct(s, out):
                self._timed(s, CHECK_ORDER, out)
            out["ok"] = bool(base_ok and out.get("correct") and out.get("speedup_geomean"))
            return out
        try:
            return {**self._session(task_id, None, fn), "gpu_note": "single-GPU slot"}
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
                lines.append(f"  {case['case']}: {case['kind']}: {case['detail']}")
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


def make_handler(executor: Executor, token: str, pool: ThreadPoolExecutor):
    routes = {"/tool/correctness": executor.correctness, "/tool/performance": executor.performance,
              "/grade": executor.grade}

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
            log.info("%s %s %s: compiled=%s correct=%s speedup=%s in %.0fs", self.path, body.get("episode"),
                     body.get("task_id"), out.get("compiled"), out.get("correct"),
                     out.get("speedup_geomean", out.get("speedup")), out["grader_s"])
            return self._send(200, out)

    return Handler


class Route:
    """The eval route: one URL in front of several aka_flydsl nodes. A request goes to the node with the most
    idle GPU slots (by in-flight count against its worker count); /health lists every node's executor entry."""

    def __init__(self, upstreams: list[str], token: str):
        self.upstreams, self.token = [u.rstrip("/") for u in upstreams], token
        self.inflight = {u: 0 for u in self.upstreams}
        self.workers = {u: 8 for u in self.upstreams}
        self.lock = threading.Lock()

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
        entries = []
        for upstream in self.upstreams:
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
        return {"ok": all(e.get("healthy") == e.get("workers") for e in entries), "executors": entries}

    def forward(self, path: str, body: bytes) -> tuple[int, bytes]:
        with self.lock:
            upstream = max(self.upstreams, key=lambda u: self.workers[u] - self.inflight[u])
            self.inflight[upstream] += 1
        try:
            return self._call(f"{upstream}{path}", body, 3 * 3600)
        except OSError as exc:
            return 200, json.dumps({"status": "error", "error": f"upstream {upstream}: {exc}"[:500]}).encode()
        finally:
            with self.lock:
                self.inflight[upstream] -= 1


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
            return self._send(*route.forward(self.path, body))

    return Handler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    r = sub.add_parser("route")
    r.add_argument("--host", default="0.0.0.0")
    r.add_argument("--port", type=int, required=True)
    r.add_argument("--token-file", required=True)
    r.add_argument("--upstreams", required=True, help="comma-separated http://node:port of aka_flydsl serve")
    for name in ("serve", "qualify"):
        p = sub.add_parser(name)
        p.add_argument("--aka", required=True, type=Path)
        p.add_argument("--gpus", default=os.environ.get("AKAF_GPUS", "0,1,2,3,4,5,6,7"))
        p.add_argument("--scratch", type=Path, default=Path(os.environ.get("TMPDIR", "/tmp")))
        if name == "serve":
            p.add_argument("--host", default="0.0.0.0")
            p.add_argument("--port", type=int, default=18300)
            p.add_argument("--token-file", required=True)
        else:
            p.add_argument("--out", required=True, type=Path)
            p.add_argument("--tasks", nargs="*")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.mode == "route":
        token = Path(args.token_file).read_text().strip()
        route = Route([u for u in args.upstreams.split(",") if u], token)
        server = ThreadingHTTPServer((args.host, args.port), make_route_handler(route, token))
        log.info("route on %s:%d -> %s", args.host, args.port, route.upstreams)
        server.serve_forever()
        return 0
    aka = Aka(args.aka)
    gpus = [g for g in args.gpus.split(",") if g]
    executor = Executor(aka, gpus, args.scratch)
    if args.mode == "qualify":
        tasks = args.tasks or sorted(t for t, info in aka.tasks.items() if info["world_size"] == 1)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(len(gpus)) as pool, args.out.open("a") as handle:
            for row in pool.map(executor.qualify, tasks):
                row.update(aka_commit=aka.commit, finished=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
                handle.write(json.dumps(row, default=str) + "\n")
                handle.flush()
                log.info("qualify %s: ok=%s speedup=%s %s", row["task_id"], row.get("ok"),
                         row.get("speedup_geomean"), row.get("error") or row.get("reason") or "")
        return 0
    token = Path(args.token_file).read_text().strip()
    pool = ThreadPoolExecutor(max_workers=len(gpus) * 4)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(executor, token, pool))
    log.info("%s on %s:%d, %d GPU workers, AKA %s, %d single-GPU tasks", EXECUTOR, args.host, args.port, len(gpus),
             aka.commit[:12], executor.health()["executors"][0]["tasks"])
    server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
