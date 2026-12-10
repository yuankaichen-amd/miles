"""cc-runner: one per rollout node; runs Claude Code episodes in hip-cc-rollout containers (plan §4.2, §5.4, §7.3).

Stdlib only: it runs on the node's host Python, next to the docker CLI.

Per episode:

* a container from ``cc_workspace.container_args`` with ``--network none`` and a non-root uid
  that is not ours (container threads would otherwise count against our per-user process limit
  on the host); the workspace is streamed into its tmpfs ``/workspace`` with tar;
* a socket directory bound read-only at ``/fwd`` with two unix sockets served here:
  ``gateway.sock`` forwards only ``POST /e/<episode>/v1/messages[...]`` to the cc-gateway and logs
  every other request as a denial; ``eval.sock`` is the eval-proxy;
* inside, ``uds_relay.py`` maps 127.0.0.1:8080 and :8081 to those sockets, and ``claude -p`` runs
  under ``timeout`` with the 2.1.311 settings from plan §2.4;
* on exit (the container calls ``/done`` on the eval-proxy) or at the wall clock, the runner
  collects ``/workspace`` and ``/tmp/cc`` with one ``docker exec tar`` and removes the container.

The eval-proxy owns the check budgets (compile 20, correctness 10, performance 4, counters 1
after correctness passed on the same code), dedupes by code hash and forwards checks to the
Crusoe HIP relay with ``(episode, seq)``. A transport error, a 5xx or an infrastructure_error is
retried once after 5 s, re-reading ``HIP_SF_URL_FILE``; if it still fails the agent is told
"check unavailable (infrastructure); not counted against your budget". 501 (counters before
Crusoe ships them) is "unavailable", never charged, and never feeds the grade.

API (bearer token from ``CC_RUNNER_TOKEN_FILE``):
    POST   /episodes                  start an episode (JSON EpisodeSpec); 202, 409, 503
    GET    /episodes/<id>?wait=<s>    long-poll for the result
    DELETE /episodes/<id>             cancel
    GET    /health                    capacity, running episodes and grader stats
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import difflib
import hashlib
import hmac
import io
import json
import logging
import os
import re
import secrets
import shutil
import sys
import tarfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cc_http  # noqa: E402
from cc_workspace import check_path_allowed, container_args, solution_code, workspace_tar  # noqa: E402

# solution/kernel.py for FlyDSL; the gateway reads the same variable for its reminders.
KERNEL_FILE = os.environ.get("CC_KERNEL_FILE", "solution/kernel.hip")
from hip_grader_client import GraderClient  # noqa: E402

logger = logging.getLogger("cc_runner")

CONTAINER_UID = int(os.environ.get("CC_CONTAINER_UID", "10001"))
# Claude Code's default and maximum Bash tool timeout. Background tasks are disabled, so a check that runs longer
# (MI355X performance checks take minutes) is killed at this limit.
BASH_TIMEOUT_MS = str(int(os.environ.get("CC_BASH_TIMEOUT_MS", "1800000")))
CHECK_ACTIONS = ("correctness", "performance", "counters")
# Each tool result the model sees is at most about TOOL_OUTPUT_CHARS: Claude Code's Bash limit, the Read limit in
# tokens (about 4 characters each), and aka-eval's own head-and-tail cap (image/aka_eval.py OUTPUT_CAP, a little
# lower so Claude Code never cuts a reply again). A check summary keeps the grader's failure detail (at most
# about 8K characters) whole.
TOOL_OUTPUT_CHARS = 16000
# Where aka-eval and the container's Bash wrapper (image/cap_output.py) save the full text of a capped output.
OUTPUT_DIR = "aka-out"
READ_MAX_OUTPUT_TOKENS = 4000
SUMMARY_CAP = {"correctness": 12000, "performance": 12000, "counters": 6000}
DEFAULT_BUDGETS = {"compile": 20, "correctness": 10, "performance": 4, "counters": 1}
# aka-eval run: a command on an MI355X in a fresh copy of the task package (route POST /run). No count cap; each
# run is bounded by its own timeout and the episode's remaining wall time. Runs queue behind grading and checks,
# so the HTTP wait allows for that queue (the route's upstream timeout is 3 hours).
RUN_PATH = "/run"
RUN_DEFAULT_TIMEOUT_S = 300
RUN_MAX_TIMEOUT_S = 600
RUN_QUEUE_ALLOWANCE_S = 3 * 3600
RUN_MAX_FILES = 256
RUN_MAX_TOTAL_BYTES = 4 * 1024 * 1024
RUN_MAX_CMD_BYTES = 16 * 1024
RUN_PATH_PART = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")
# A budget of None or below 0 means no cap on that action, and max_turns <= 0 no cap on model calls; the wall
# clock and the context window still end the session.
def uncapped(budget) -> bool:
    return budget is None or budget < 0
TOOLS = "Bash,Read,Write,Edit,Glob,Grep"
DISALLOWED_TOOLS = "Task,Agent,WebFetch,WebSearch,NotebookEdit,TodoWrite,KillShell,BashOutput"
COLLECT_LIMIT = 64 * 1024 * 1024
SAFE = re.compile(r"[^A-Za-z0-9_.-]")


def container_labels() -> dict[str, str]:
    """``cc.role=rollout`` plus ``CC_CONTAINER_LABEL`` (``key=value``), so cc_node.sh can clean up its job."""
    labels = {"cc.role": "rollout"}
    extra = os.environ.get("CC_CONTAINER_LABEL", "")
    if "=" in extra:
        key, value = extra.split("=", 1)
        labels[key] = value
    return labels


def safe_name(text: str) -> str:
    return SAFE.sub("_", text)[:120]


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class JsonlLog:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = path.open("a", buffering=1)

    def __call__(self, event: str, **fields) -> None:
        self.handle.write(json.dumps({"t": round(time.time(), 3), "event": event, **fields}) + "\n")

    def close(self) -> None:
        self.handle.close()


@dataclass
class EpisodeSpec:
    episode: str
    task_id: str
    task_version: str
    workspace_dir: str
    gateway_url: str
    gateway_token: str = field(repr=False)
    model: str
    split: str = "train"
    prompt: str = ""
    max_turns: int = 40
    wall_s: int = 1200
    max_output_tokens: int = 16384
    budgets: dict = field(default_factory=dict)
    counters_enabled: bool = True
    kb: bool = True
    effort: str = ""
    track_best: bool = False
    gpu_run: bool = False
    # Claude Code auto-compacts once the context reaches about compact_at tokens of the served context_tokens
    # window; 0 keeps auto-compact off (the session ends at the window instead).
    context_tokens: int = 0
    compact_at: int = 0
    # Final submit round (the gateway runs it; final_s = 0: off). Claude Code's timeout and the check deadline
    # extend by final_s, and while the round is active only final_checks correctness checks run.
    final_s: float = 0.0
    final_checks: int = 1
    # AKA budget_mode "time": an early session end with at least TIME_RESUME_MIN_S of wall_s left resumes the same
    # Claude Code session with AKA's continuation prompt, up to TIME_RESUME_MAX_SESSIONS sessions in all.
    time_resume: bool = False
    # Appended to the first prompt only (smoke tests, e.g. to force an early exit).
    prompt_suffix: str = ""

    @classmethod
    def from_json(cls, body: dict) -> "EpisodeSpec":
        known = set(cls.__dataclass_fields__)
        missing = [k for k in ("episode", "task_id", "task_version", "workspace_dir", "gateway_url",
                               "gateway_token", "model") if not body.get(k)]
        if missing:
            raise cc_http.HTTPError(400, f"missing fields: {missing}")
        spec = cls(**{k: v for k, v in body.items() if k in known})
        check_path_allowed(spec.workspace_dir)
        if not Path(spec.workspace_dir, KERNEL_FILE).is_file():
            raise cc_http.HTTPError(400, "workspace_dir is not a rendered workspace")
        if not spec.kb and "/kb" in spec.prompt:
            raise cc_http.HTTPError(400, "a /kb-off episode's prompt must not mention /kb")
        return spec

    def public(self) -> dict:
        return {k: v for k, v in asdict(self).items() if k not in ("gateway_token", "prompt")}


# ---------------------------------------------------------------- eval-proxy


def _passed(body: dict) -> bool:
    for key in ("passed", "correct", "pass"):
        if isinstance(body.get(key), bool):
            return body[key]
    return str(body.get("status", body.get("verdict", ""))).lower() in ("pass", "passed", "ok", "correct")


def grader_error(body: dict) -> str | None:
    """A 200 reply that reports the grader's own failure (e.g. a profiling timeout), not a verdict."""
    candidates = [body]
    for key in ("summary", "text"):
        text = body.get(key)
        if isinstance(text, str) and text.lstrip().startswith("{"):
            try:
                inner = json.loads(text)
            except ValueError:
                continue
            if isinstance(inner, dict):
                candidates.append(inner)
    for item in candidates:
        if str(item.get("status", "")).lower() == "error" and "compiled" not in item and "correct" not in item:
            return str(item.get("detail") or item.get("error") or "grader error")[:200]
    return None


def perf_speedup(body: dict) -> float | None:
    """``speedup_geomean`` of a clean performance reply (no error, method consistent), else None."""
    candidates = [body]
    for key in ("summary", "text"):
        text = body.get(key)
        if isinstance(text, str) and text.lstrip().startswith("{"):
            try:
                inner = json.loads(text)
            except ValueError:
                continue
            if isinstance(inner, dict):
                candidates.append(inner)
    for item in candidates:
        value = item.get("speedup_geomean")
        if isinstance(value, (int, float)) and value > 0 and not item.get("error") \
                and item.get("method_consistent") is not False:
            return float(value)
    return None


def reward_for(speedup: float) -> float:
    """The grader's score for an accepted kernel (AgentKernelArena score.py, threshold 1.05)."""
    return max(0.0, 1.0 - 1.05 / speedup)


def summarize(action: str, body: dict, cap: int) -> str:
    text = body.get("summary") or body.get("text")
    if not isinstance(text, str):
        shown = {k: v for k, v in body.items() if k not in ("episode", "seq", "task_version", "code")}
        text = json.dumps(shown, separators=(",", ":"))
    return text if len(text) <= cap else text[: cap - 15] + "\n[truncated]"


def run_request_problem(files, cmd) -> str | None:
    """Why the /run route would refuse this request (its 400s), checked before anything is sent."""
    if not isinstance(cmd, str) or not cmd.strip() or len(cmd.encode()) > RUN_MAX_CMD_BYTES:
        return f"the command must be non-empty and at most {RUN_MAX_CMD_BYTES // 1024} KiB"
    if not isinstance(files, dict) or not ({"kernel.py", "kernel.hip"} & set(files)):
        return "no solution/kernel file to run"
    if len(files) > RUN_MAX_FILES:
        return f"{len(files)} files; at most {RUN_MAX_FILES} can be sent"
    total = 0
    for name, text in files.items():
        if not isinstance(name, str) or not isinstance(text, str):
            return "files must map relative paths to text"
        if not all(RUN_PATH_PART.fullmatch(part) for part in name.split("/")):
            return f"{name!r} is not a plain relative path (letters, digits, _ . - in each part)"
        total += len(text.encode())
    if total > RUN_MAX_TOTAL_BYTES:
        return f"files total over {RUN_MAX_TOTAL_BYTES // (1024 * 1024)} MiB"
    return None


def run_text(body: dict, timeout: int) -> str:
    """The run's exit status and output; the route already caps stdout and stderr together (head and tail)."""
    stdout, stderr = str(body.get("stdout") or ""), str(body.get("stderr") or "")
    wall = body.get("wall_s")
    took = f" in {float(wall):.1f} s" if wall is not None else ""
    code = body["exit_code"]
    if body.get("timed_out"):
        head = f"run on MI355X: timed out after {timeout} s (killed)"
    elif code < 0:
        head = f"run on MI355X: exit {code} (killed by signal {-code}){took}"
    else:
        head = f"run on MI355X: exit {code}{took}"
    if isinstance(body.get("queue_s"), (int, float)) and body["queue_s"] >= 1:
        head += f", after {float(body['queue_s']):.0f} s waiting for the GPU"
    parts = [head]
    if body.get("truncated"):
        parts.append(f"(output cut to its head and tail: stdout {body.get('stdout_chars', '?')} chars, "
                     f"stderr {body.get('stderr_chars', '?')} chars in full)")
    if stdout:
        parts.append("--- stdout ---\n" + stdout)
    if stderr:
        parts.append("--- stderr ---\n" + stderr)
    if not stdout and not stderr:
        parts.append("(no output)")
    return "\n".join(parts)


class EvalProxy:
    def __init__(self, spec: EpisodeSpec, client: GraderClient, log: JsonlLog, pool, *, retry_delay_s: float = 5.0,
                 denial_log: JsonlLog | None = None, max_consecutive_timeouts: int = 1, final_probe=None):
        self.spec = spec
        # final_probe(): whether the gateway has started this episode's final round (blocking; run in the pool).
        self.final_probe = final_probe
        self.final_active = False
        self.final_checked_at = 0.0
        self.final_used = 0
        self.submitted: dict | None = None
        self.client = client
        self.log = log
        self.denial_log = denial_log
        self.pool = pool
        self.retry_delay_s = retry_delay_s
        self.token = secrets.token_urlsafe(24)
        self.budgets = {**DEFAULT_BUDGETS, **(spec.budgets or {})}
        self.used = dict.fromkeys(self.budgets, 0)
        self.unavailable = dict.fromkeys(CHECK_ACTIONS, 0)
        self.cache: dict[tuple[str, str], str] = {}
        self.passed: set[str] = set()
        self.compiled_ok: set[str] = set()
        self.seq = 0
        self.lock = asyncio.Lock()
        self.done = asyncio.Event()
        self.done_info: dict = {}
        self.denials = 0
        # A grader timeout is uncharged, so the budgets do not bound it: cap consecutive timeouts per
        # action, clamp each call to the episode's remaining wall time, and send nothing once it ends.
        self.max_consecutive_timeouts = max_consecutive_timeouts
        self.consecutive_timeouts = dict.fromkeys(CHECK_ACTIONS, 0)
        self.timeouts = dict.fromkeys(CHECK_ACTIONS, 0)
        self.deadline: float | None = None
        self.closed = False
        self.inflight = 0
        # track_best: the fastest kernel that passed correctness and had a clean performance check
        self.correct_code: dict[str, str] = {}
        self.speedups: dict[str, float] = {}
        self.best_sha: str | None = None
        self.replies: list[dict] = []
        self.runs = {"sent": 0, "ok": 0, "nonzero_exit": 0, "timed_out": 0, "unavailable": 0, "seconds": 0.0}

    def arm(self, seconds: float) -> None:
        """Start the wall clock: no grader call may outlast it."""
        self.deadline = time.time() + seconds

    def close(self) -> None:
        self.closed = True

    def _event(self, event: str, **fields) -> None:
        if not self.closed:
            self.log(event, **fields)
            if event == "check":
                self.replies.append(fields)

    def _exhausted(self, action: str) -> bool:
        budget = self.budgets.get(action)
        return not uncapped(budget) and self.used[action] >= budget

    def _count(self, action: str) -> str:
        budget = self.budgets.get(action)
        return f"{self.used[action]} (no cap)" if uncapped(budget) else f"{self.used[action]}/{budget}"

    def status_text(self) -> str:
        return "budgets used: " + ", ".join(f"{k} {self._count(k)}" for k in self.budgets)

    def deny(self, **fields) -> None:
        self.denials += 1
        self.log("eval_denied", **fields)
        if self.denial_log is not None:
            self.denial_log("eval_denied", episode=self.spec.episode, **fields)

    async def handle(self, request: cc_http.Request) -> bytes:
        if not hmac.compare_digest(request.bearer(), self.token):
            self.deny(method=request.method, path=request.path[:200], reason="token")
            return cc_http.json_response(401, {"ok": False, "text": "unauthorized"})
        if request.method != "POST":
            self.deny(method=request.method, path=request.path[:200], reason="method")
            raise cc_http.HTTPError(405, "POST only")
        body = request.json()
        if request.path == "/compile":
            return cc_http.json_response(200, self.compile_grant(str(body.get("sha256", ""))))
        if request.path == "/compile/result":
            if body.get("ok"):
                self.compiled_ok.add(str(body.get("sha256", "")))
            self.log("compile_result", sha=str(body.get("sha256", ""))[:16], ok=bool(body.get("ok")))
            return cc_http.json_response(200, {"ok": True})
        if request.path == "/status":
            return cc_http.json_response(200, {"ok": True, "text": self.status_text()})
        if request.path == "/check":
            action, code = body.get("action"), body.get("code")
            if action not in CHECK_ACTIONS or not isinstance(code, str):
                raise cc_http.HTTPError(400, "action must be correctness|performance|counters with code")
            ok, text = await self.check(action, code)
            return cc_http.json_response(200, {"ok": ok, "text": text})
        if request.path == "/run":
            ok, text = await self.run_on_gpu(body.get("files"), body.get("cmd"), body.get("timeout_s"))
            return cc_http.json_response(200, {"ok": ok, "text": text})
        if request.path == "/submit":
            code = body.get("code")
            if not isinstance(code, str):
                raise cc_http.HTTPError(400, "code is required")
            source = str(body.get("source", ""))[:200]
            self.submitted = {"sha": sha256(code)[:16], "source": source, "final": await self.in_final_round(),
                              "t": round(time.time(), 1)}
            self._event("submit", **self.submitted)
            ok, text = await self.check("correctness", code)
            return cc_http.json_response(200, {"ok": ok, "text": f"submitted {source} as solution/; it is graded if "
                                                             f"it is still there at the end.\n{text}"})
        if request.path == "/done":
            self.done_info = {k: body.get(k) for k in ("exit", "reason")}
            self.log("done", **self.done_info)
            self.done.set()
            return cc_http.json_response(200, {"ok": True})
        self.deny(method=request.method, path=request.path[:200], reason="route")
        raise cc_http.HTTPError(404, "unknown route")

    def compile_grant(self, sha: str) -> dict:
        if self._exhausted("compile"):
            self.log("compile", sha=sha[:16], granted=False)
            return {"ok": False, "text": f"compile budget exhausted ({self.budgets['compile']} used)"}
        self.used["compile"] += 1
        self.log("compile", sha=sha[:16], granted=True, used=self.used["compile"])
        return {"ok": True, "text": f"compile {self._count('compile')}"}

    async def in_final_round(self) -> bool:
        """Sticky once the gateway reports the round; probed at most every 2 s."""
        if self.final_active or not self.spec.final_s or self.final_probe is None:
            return self.final_active
        if time.time() - self.final_checked_at >= 2.0:
            self.final_checked_at = time.time()
            try:
                active = await asyncio.get_running_loop().run_in_executor(self.pool, self.final_probe)
            except Exception as exc:  # noqa: BLE001
                self.log("final_probe_error", error=f"{type(exc).__name__}: {exc}"[:200])
                active = False
            if active:
                self.final_active = True
                self._event("final_round", used=dict(self.used))
        return self.final_active

    async def check(self, action: str, code: str) -> tuple[bool, str]:
        async with self.lock:
            if await self.in_final_round():
                return await self._final_check(action, code)
            if action != "performance" or not self.spec.track_best:
                return await self._check(action, code)
            return await self._performance_with_correctness(code)

    async def _final_check(self, action: str, code: str) -> tuple[bool, str]:
        if action != "correctness":
            return False, f"{action} is not available in the final round; not run. Only `aka-eval correctness` is."
        if ("correctness", sha256(code)) not in self.cache and self.final_used >= self.spec.final_checks:
            return False, ("the final round's correctness check is used up; not run. The kernel in solution/ at the "
                           "end is graded as it is.")
        before = self.used["correctness"]
        ok, text = await self._check("correctness", code, final=True)
        if self.used["correctness"] > before:
            self.final_used += 1
        return ok, text

    def best(self) -> tuple[str, str, float] | None:
        """(sha256, code, speedup) of the fastest kernel that passed correctness and was timed cleanly."""
        if self.best_sha is None:
            return None
        return self.best_sha, self.correct_code[self.best_sha], self.speedups[self.best_sha]

    def _update_best(self, digest: str) -> None:
        if digest in self.correct_code and digest in self.speedups:
            if self.best_sha is None or self.speedups[digest] > self.speedups[self.best_sha]:
                self.best_sha = digest
                self._event("best", sha=digest[:16], speedup=self.speedups[digest])

    async def _performance_with_correctness(self, code: str) -> tuple[bool, str]:
        """One command gives correctness and speed: correctness first (unless this exact code already has a
        verdict), and the performance check only for code that passed, so a wrong kernel costs no
        performance budget."""
        digest = sha256(code)
        parts = []
        if ("performance", digest) not in self.cache and ("correctness", digest) not in self.cache:
            ok, text = await self._check("correctness", code)
            parts.append(text)
            if not ok and not self._exhausted("correctness"):
                return False, text + "\nperformance not run (correctness check did not complete); not charged"
        if ("correctness", digest) in self.cache and digest not in self.passed:
            if not parts:
                parts.append(self.cache[("correctness", digest)])
            parts.append("performance not run: this code failed correctness; not charged")
            return True, "\n".join(parts)
        ok, text = await self._check("performance", code)
        parts.append(text)
        if ok and digest in self.speedups and self.spec.final_s:
            best = self.best()
            line = f"speedup {self.speedups[digest]:.3f}x."
            if best is not None:
                line += (f" Fastest correct kernel so far: {best[2]:.3f}x. Only the kernel in solution/ at the end of "
                         "the episode is graded.")
            parts.append(line)
        elif ok and digest in self.speedups:
            speedup = self.speedups[digest]
            best = self.best()
            line = (f"speedup {speedup:.3f}x -> score {reward_for(speedup):.3f} if graded "
                    f"(score = max(0, 1 - 1.05/speedup); 0 at or below 1.05x).")
            if best is not None:
                line += (f" Best correct kernel so far: {best[2]:.3f}x (score {reward_for(best[2]):.3f}). At the end "
                         f"the better of that kernel and your final {KERNEL_FILE} is graded.")
            parts.append(line)
        return ok, "\n".join(parts)

    async def _check(self, action: str, code: str, final: bool = False) -> tuple[bool, str]:
        digest = sha256(code)
        cached = self.cache.get((action, digest))
        if cached is not None:
            self.log("check", action=action, sha=digest[:16], kind="cached", charged=False)
            return True, cached + f"\n(same code as an earlier {action} check; not charged)"
        if action == "counters" and not self.spec.counters_enabled:
            self.unavailable[action] += 1
            return False, "counters unavailable in this run; not counted against your budget"
        if action == "counters" and digest not in self.passed:
            return False, "counters needs a passing correctness check on this exact code first; not charged"
        if self._exhausted(action) and not final:
            self.log("check", action=action, sha=digest[:16], kind="budget", charged=False)
            return False, f"{action} budget exhausted ({self.budgets[action]} used); not run"
        if self.closed or self.done.is_set():
            return False, f"{action} not run: the episode is over; not counted against your budget"
        remaining = None if self.deadline is None else self.deadline - time.time()
        if remaining is not None and remaining <= 0:
            self._event("check", action=action, sha=digest[:16], kind="deadline", charged=False)
            return False, f"{action} not run: the episode's time limit has passed; not counted against your budget"
        if self.consecutive_timeouts[action] >= self.max_consecutive_timeouts:
            self.unavailable[action] += 1
            self._event("check", action=action, sha=digest[:16], kind="timeout_cap", charged=False)
            return False, (f"{action} unavailable: the grader timed out on an earlier {action} check in this "
                           "episode; not counted against your budget")
        timeout = self.client.timeout if remaining is None else min(self.client.timeout, remaining)
        self.seq += 1
        payload = {"episode": self.spec.episode, "seq": self.seq, "task_id": self.spec.task_id,
                   "task_version": self.spec.task_version, "code": code}
        started = time.time()
        loop = asyncio.get_running_loop()
        self.inflight += 1
        try:
            result = await loop.run_in_executor(
                self.pool, lambda: self.client.call_with_retry("POST", f"/tool/{action}", payload,
                                                               retries=1, delay_s=self.retry_delay_s,
                                                               timeout=timeout, terminal_timeout=True))
        finally:
            self.inflight -= 1
        seconds = time.time() - started
        event = {"action": action, "seq": self.seq, "sha": digest[:16], "kind": result.kind,
                 "status": result.status, "seconds": round(seconds, 2), "error": result.error}
        if result.body:
            event["reply"] = result.body
        failure = grader_error(result.body or {}) if result.kind == "ok" else None
        # A grader-side build timeout can come back as a late error reply rather than a socket timeout.
        if result.timed_out or ((result.kind != "ok" or failure is not None) and seconds >= 0.9 * timeout):
            self.consecutive_timeouts[action] += 1
            self.timeouts[action] += 1
            event["timed_out"] = True
        elif result.kind == "ok" and failure is None:
            self.consecutive_timeouts[action] = 0
        if failure is not None:
            self.unavailable[action] += 1
            self._event("check", charged=False, grader_error=failure, **event)
            return False, f"{action} unavailable ({failure}); not counted against your budget"
        if result.kind == "ok":
            self.used[action] += 1
            passed = _passed(result.body or {}) if action == "correctness" else None
            if passed:
                self.passed.add(digest)
                if self.spec.track_best:
                    self.correct_code[digest] = code
                    self._update_best(digest)
            if action == "performance" and self.spec.track_best \
                    and (speedup := perf_speedup(result.body or {})) is not None:
                self.speedups[digest] = speedup
                self._update_best(digest)
            header = f"{action} check {self._count(action)} on MI355X:\n"
            text = header + summarize(action, result.body or {}, SUMMARY_CAP[action] - len(header))
            self.cache[(action, digest)] = text
            self._event("check", charged=True, passed=passed, **event)
            return True, text
        self.unavailable[action] += 1
        self._event("check", charged=False, **event)
        if result.kind == "unsupported":
            return False, f"{action} unavailable on the grader pool right now; not counted against your budget"
        if result.kind == "rejected":
            reason = str((result.body or {}).get("error", ""))[:300]
            return False, f"{action} check rejected (HTTP {result.status}: {reason}); not counted against your budget"
        return False, f"{action} check unavailable (infrastructure); not counted against your budget"

    async def run_on_gpu(self, files, cmd, timeout_s) -> tuple[bool, str]:
        """``aka-eval run``: the workspace files and a shell command, run once on an MI355X in the grading container."""
        if not self.spec.gpu_run:
            return False, "aka-eval run is not available in this run"
        if await self.in_final_round():
            return False, "aka-eval run is not available in the final round; not run. Only `aka-eval correctness` is."
        problem = run_request_problem(files, cmd)
        if problem:
            return False, f"run not sent: {problem}"
        try:
            timeout = int(timeout_s) if timeout_s is not None else RUN_DEFAULT_TIMEOUT_S
        except (TypeError, ValueError):
            return False, "run not sent: timeout must be a whole number of seconds"
        if not 1 <= timeout <= RUN_MAX_TIMEOUT_S:
            return False, f"run not sent: timeout must be 1-{RUN_MAX_TIMEOUT_S} s"
        if self.closed or self.done.is_set():
            return False, "run not sent: the episode is over"
        remaining = None if self.deadline is None else self.deadline - time.time()
        if remaining is not None:
            if remaining <= 5:
                return False, "run not sent: the episode's time limit has passed"
            timeout = max(1, min(timeout, int(remaining - 5)))
        self.seq += 1
        payload = {"episode": self.spec.episode, "task_id": self.spec.task_id, "task_version": self.spec.task_version,
                   "files": files, "cmd": cmd, "timeout_s": timeout}
        http_timeout = timeout + RUN_QUEUE_ALLOWANCE_S
        if remaining is not None:
            http_timeout = min(http_timeout, remaining)
        loop = asyncio.get_running_loop()
        self.runs["sent"] += 1
        started = time.time()
        self.inflight += 1
        try:
            for attempt in range(2):
                result = await loop.run_in_executor(
                    self.pool, lambda: self.client.call_with_retry("POST", RUN_PATH, payload, retries=1,
                                                                   delay_s=self.retry_delay_s, timeout=http_timeout,
                                                                   terminal_timeout=True))
                body = result.body or {}
                # A 200 with status "error" is the executor failing before the command ran; safe to send again.
                executor_error = result.kind == "ok" and str(body.get("status", "")).lower() == "error"
                if not executor_error or attempt or (self.deadline is not None
                                                     and self.deadline - time.time() < timeout + 10):
                    break
                self._event("run_retry", seq=self.seq, error=str(body.get("error"))[:300])
                await asyncio.sleep(self.retry_delay_s)
        finally:
            self.inflight -= 1
        seconds = round(time.time() - started, 2)
        event = {"seq": self.seq, "kind": result.kind, "status": result.status, "seconds": seconds,
                 "cmd": cmd[:300], "files": sorted(files)[:20], "timeout_s": timeout, "error": result.error}
        if result.kind != "ok" or not isinstance(body.get("exit_code"), int):
            self.runs["unavailable"] += 1
            self._event("run", **event, reply={k: body.get(k) for k in ("status", "error", "detail") if k in body})
            if result.kind == "rejected":
                reason = str(body.get("error") or body.get("detail") or "")[:300]
                return False, f"run rejected (HTTP {result.status}: {reason}); nothing ran"
            if result.timed_out:
                return False, "run unavailable: no reply from the MI355X pool in time"
            return False, "run unavailable (infrastructure, nothing ran); try again"
        self.runs["ok"] += 1
        self.runs["seconds"] = round(self.runs["seconds"] + float(body.get("wall_s") or seconds), 2)
        if body.get("timed_out"):
            self.runs["timed_out"] += 1
        elif body["exit_code"] != 0:
            self.runs["nonzero_exit"] += 1
        self._event("run", **event, exit_code=body["exit_code"], wall_s=body.get("wall_s"),
                    timed_out=bool(body.get("timed_out")), queue_s=body.get("queue_s"), gpu=body.get("gpu"),
                    stdout_chars=body.get("stdout_chars"), stderr_chars=body.get("stderr_chars"),
                    truncated=bool(body.get("truncated")))
        return True, run_text(body, timeout)

    def metrics(self) -> dict:
        out = {"used": dict(self.used), "budgets": dict(self.budgets), "unavailable": dict(self.unavailable),
               "checks_sent": self.seq, "correctness_passed_hashes": len(self.passed),
               "timeouts": dict(self.timeouts), "checks_inflight": self.inflight, "runs": dict(self.runs),
               "final_round": {"seen": self.final_active, "correctness": self.final_used, "submitted": self.submitted}}
        if (best := self.best()) is not None:
            out["best"] = {"sha": best[0][:16], "speedup": best[2]}
        return out


# ---------------------------------------------------------------- gateway forwarder

HOP_HEADERS = {"connection", "keep-alive", "proxy-connection", "transfer-encoding", "content-length", "host", "te",
               "upgrade", "proxy-authorization"}


class GatewayForwarder:
    """The policy boundary for model traffic: the only route out is the episode's /v1/messages."""

    def __init__(self, spec: EpisodeSpec, log: JsonlLog, denial_log: JsonlLog | None = None):
        self.spec = spec
        self.log = log
        self.denial_log = denial_log
        parts = urlsplit(spec.gateway_url)
        self.host, self.port = parts.hostname, parts.port or 80
        self.prefix = parts.path.rstrip("/")
        self.allowed_prefix = f"/e/{spec.episode}/v1/messages"
        self.requests = 0
        self.denials = 0

    def deny(self, **fields) -> None:
        self.denials += 1
        self.log("gateway_denied", **fields)
        if self.denial_log is not None:
            self.denial_log("gateway_denied", episode=self.spec.episode, **fields)

    def allowed(self, method: str, path: str) -> bool:
        if method != "POST" or ".." in path or "%" in path or "//" in path:
            return False
        return path == self.allowed_prefix or path.startswith(self.allowed_prefix + "/")

    async def __call__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            raw, method, target, version, headers = await cc_http.read_head(reader)
            path = urlsplit(target).path
            if not self.allowed(method, path):
                self.deny(method=method, path=path[:200], reason="not allowlisted")
                writer.write(cc_http.json_response(403, {"type": "error", "error": {
                    "type": "permission_error", "message": "only the episode's /v1/messages is reachable"}}))
                await writer.drain()
                return
            body = await cc_http.read_body(reader, headers)
            self.requests += 1
            up_reader, up_writer = await asyncio.open_connection(self.host, self.port)
            kept = [(k, v) for k, v in headers if k.lower() not in HOP_HEADERS]
            head = [f"{method} {self.prefix}{target} HTTP/1.1", f"Host: {self.host}:{self.port}",
                    f"Content-Length: {len(body)}", "Connection: close"] + [f"{k}: {v}" for k, v in kept]
            up_writer.write(("\r\n".join(head) + "\r\n\r\n").encode("latin-1") + body)
            await up_writer.drain()
            while True:
                chunk = await up_reader.read(65536)
                if not chunk:
                    break
                writer.write(chunk)
                await writer.drain()
            up_writer.close()
        except (cc_http.HTTPError, ConnectionError, asyncio.IncompleteReadError, OSError) as exc:
            if isinstance(exc, cc_http.HTTPError):
                self.deny(reason="malformed request", error=str(exc)[:200])
            else:
                self.log("gateway_error", error=type(exc).__name__)
            try:
                writer.write(cc_http.json_response(502, {"type": "error", "error": {
                    "type": "api_error", "message": "gateway unreachable"}}))
                await writer.drain()
            except ConnectionError:
                pass
        finally:
            writer.close()


# ---------------------------------------------------------------- container helpers


class Docker:
    """Short-lived docker CLI calls, capped so their threads stay under the per-user process limit."""

    def __init__(self, concurrency: int):
        self.sem = asyncio.Semaphore(concurrency)
        self.env = {**os.environ, "GOMAXPROCS": "2"}

    async def run(self, *args: str, stdin: bytes | None = None, timeout: float = 120.0) -> tuple[int, bytes, bytes]:
        async with self.sem:
            proc = await asyncio.create_subprocess_exec(
                "docker", *args, stdin=asyncio.subprocess.PIPE if stdin is not None else asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, env=self.env)
            try:
                out, err = await asyncio.wait_for(proc.communicate(stdin), timeout)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
                return 124, b"", b"docker call timed out"
            return proc.returncode, out, err


def claude_env(spec: EpisodeSpec) -> dict[str, str]:
    """Plan §2.4, names checked against the 2.1.311 binary."""
    env = {
        "ANTHROPIC_BASE_URL": f"http://127.0.0.1:8080/e/{spec.episode}",
        "ANTHROPIC_MODEL": spec.model,
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": "bg-stub",
        "ANTHROPIC_SMALL_FAST_MODEL": "bg-stub",
        "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(spec.max_output_tokens),
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
        "CLAUDE_CODE_DISABLE_BACKGROUND_TASKS": "1",
        "CLAUDE_CODE_DISABLE_TERMINAL_TITLE": "1",
        "CLAUDE_CODE_MAX_TOOL_USE_CONCURRENCY": "1",
        "CLAUDE_CODE_FILE_READ_MAX_OUTPUT_TOKENS": str(READ_MAX_OUTPUT_TOKENS),
        "ENABLE_TOOL_SEARCH": "false",
        "DISABLE_AUTOUPDATER": "1",
        "DISABLE_TELEMETRY": "1",
        "DISABLE_ERROR_REPORTING": "1",
        "DISABLE_BUG_COMMAND": "1",
        "DISABLE_COST_WARNINGS": "1",
        "BASH_DEFAULT_TIMEOUT_MS": BASH_TIMEOUT_MS,
        "BASH_MAX_TIMEOUT_MS": BASH_TIMEOUT_MS,
        "BASH_MAX_OUTPUT_LENGTH": str(TOOL_OUTPUT_CHARS),
        "IS_SANDBOX": "1",
        "NO_PROXY": "127.0.0.1,localhost",
        "no_proxy": "127.0.0.1,localhost",
        "HOME": "/home/agent",
        "USER": "agent",
        "LOGNAME": "agent",
        "CC_EVAL_URL": "http://127.0.0.1:8081",
        "CC_EVAL_TOKEN_FILE": "/home/agent/.cc/eval_token",
        "CC_TARGET_LANGUAGE": os.environ.get("CC_TARGET_LANGUAGE", "hip"),
    }
    if spec.effort:
        env["CLAUDE_CODE_EFFORT_LEVEL"] = spec.effort
    env.update(compaction_env(spec))
    return env


def compaction_env(spec: EpisodeSpec) -> dict[str, str]:
    """Claude Code 2.1.311 treats the served model as unknown, with a 200K window and auto-compact at that window
    less the output reserve (max output tokens) and a 13K buffer. CLAUDE_CODE_MAX_CONTEXT_TOKENS gives it the real
    window, so its own "Prompt is too long" limit is the server's; CLAUDE_AUTOCOMPACT_PCT_OVERRIDE then sets the
    trigger to that percentage of the window less the output reserve (measured with tests/probe_compact.py)."""
    if spec.compact_at <= 0 or spec.context_tokens <= 0:
        return {"DISABLE_AUTO_COMPACT": "1"}
    usable = spec.context_tokens - spec.max_output_tokens
    pct = max(1, min(99, round(100 * spec.compact_at / usable)))
    return {"CLAUDE_CODE_MAX_CONTEXT_TOKENS": str(spec.context_tokens), "CLAUDE_AUTOCOMPACT_PCT_OVERRIDE": str(pct)}


def compaction_threshold(spec: EpisodeSpec) -> int:
    """The context size at which Claude Code compacts under compaction_env (0: never)."""
    pct = compaction_env(spec).get("CLAUDE_AUTOCOMPACT_PCT_OVERRIDE")
    return int(spec.context_tokens - spec.max_output_tokens) * int(pct) // 100 if pct else 0


def system_append(spec: EpisodeSpec) -> str:
    """Appended to Claude Code's system prompt; its "Context management" section says there is no need to wrap
    up early, which is false here (the episode has a hard wall clock), and promises a summary, which only holds
    when the episode auto-compacts."""
    minutes = int(round(spec.wall_s / 60))
    compact_at = compaction_threshold(spec)
    if spec.max_turns > 0:
        limits = f"{minutes} minutes of wall clock and {spec.max_turns} model calls"
    elif compact_at:
        limits = f"{minutes} minutes of wall clock (there is no limit on model calls)"
    else:
        limits = f"{minutes} minutes of wall clock and a fixed context window (there is no limit on model calls)"
    if compact_at:
        context = (f"When the conversation reaches about {compact_at // 1000}K tokens it is summarized automatically "
                   "and the session continues from that summary, so keep the facts you will need (the best kernel "
                   "so far, its check results, what failed and why) in files under the workspace as well. The "
                   "session ends when the wall clock runs out, and only the files on disk at that moment count.")
    elif spec.final_s:
        context = ("There is no summarization and no further context window. When either limit is nearly reached, a "
                   "harness note starts a short final round to put the kernel you want graded in solution/; then the "
                   "session ends, and only the files on disk at that moment count.")
    else:
        context = ("There is no summarization and no further context window; the session simply ends when either "
                   "limit is reached, and only the files on disk at that moment count.")
    return (
        "# Budget for this session (overrides \"Context management\" above)\n"
        f"This session has hard limits: {limits}. {context} Ignore the statement above that you don't need to wrap "
        "up early: produce a correct, compiled result early, then improve it while time remains. Keep each "
        "reasoning step short and act on it; do not spend more than a few thousand tokens thinking before a tool "
        "call.\n"
    )


# AKA 1.0.0 src/tools/agent_time_budget.py and src/prompts/agent_budget.py (budget_mode "time").
TIME_RESUME_MIN_S = 600
TIME_RESUME_MAX_SESSIONS = 20
TIME_RESUME_FINISH_MARGIN_S = 300
TIME_BUDGET_GUIDANCE = (
    "\n\nThere is no fixed number of versions for this optimization: keep proposing, "
    "measuring and refining improvements for as long as the wall-clock budget allows. "
    "If you end your turn early, the framework may resume this session with the "
    "remaining time."
)


def time_budget_continuation(remaining_s: float) -> str:
    minutes = max(0, int(remaining_s // 60))
    margin = max(1, TIME_RESUME_FINISH_MARGIN_S // 60)
    return (
        f"About {minutes} minutes of the wall-clock budget remain, and this session will be "
        "stopped when they run out. Continue optimizing: look for further improvements, "
        "validate each one with the task's compile, correctness and performance commands, "
        "and keep the best correct implementation at the declared candidate paths. Finish "
        f"your last change and its checks at least {margin} minutes before the budget expires."
    )


RUN_SH_SINGLE = r"""timeout -s TERM -k 15 {wall} claude -p --model "$ANTHROPIC_MODEL" --output-format stream-json --verbose \
  {max_turns}--dangerously-skip-permissions --tools "{tools}" --disallowedTools "{disallowed}" \
  --no-session-persistence --disable-slash-commands --strict-mcp-config \
  --append-system-prompt "$(cat /home/agent/.cc/system_append.md)" \
  < /home/agent/.cc/prompt.md > /tmp/cc/stream.jsonl 2> /tmp/cc/stderr.txt
rc=$?
"""

# The deadline is fixed when the first session starts; a continuation's hard timeout runs to that deadline plus the
# final round (as the single session's does), and its prompt counts the minutes left of wall_s.
RUN_SH_RESUME = r"""claude_session() {{
  timeout -s TERM -k 15 "$1" claude -p --model "$ANTHROPIC_MODEL" --output-format stream-json --verbose \
    {max_turns}--dangerously-skip-permissions --tools "{tools}" --disallowedTools "{disallowed}" \
    "$2" "$SID" --disable-slash-commands --strict-mcp-config \
    --append-system-prompt "$(cat /home/agent/.cc/system_append.md)" \
    < "$3" >> /tmp/cc/stream.jsonl 2>> /tmp/cc/stderr.txt
}}
log_session() {{ echo "{{\"session\": $n, \"start\": $1, \"end\": $(date +%s), \"rc\": $rc, \"remaining_s\": $2}}" >> /tmp/cc/sessions.jsonl; }}
SID=$(cat /proc/sys/kernel/random/uuid)
start=$(date +%s); deadline=$(( start + {wall_s} )); hard=$(( start + {wall} ))
: > /tmp/cc/stream.jsonl
n=1
claude_session {wall} --session-id /home/agent/.cc/prompt.md
rc=$?
log_session "$start" {wall_s}
while [ $rc -eq 0 ] && [ $n -lt {max_sessions} ]; do
  now=$(date +%s); remaining=$(( deadline - now ))
  [ $remaining -ge {min_resume} ] || break
  n=$(( n + 1 ))
  python3 -c 'import sys; open("/tmp/cc/continue.md", "w").write(sys.argv[1].replace("{{MINUTES}}", str(int(sys.argv[2]) // 60)))' \
    "$(cat /home/agent/.cc/continue.md)" "$remaining"
  claude_session $(( hard - now )) --resume /tmp/cc/continue.md
  rc=$?
  log_session "$now" "$remaining"
done
"""

RUN_SH = r"""#!/bin/bash
# Claude Code inside the rollout container; the tokens are read from tmpfs files, never argv.
set -u
{exports}
export ANTHROPIC_AUTH_TOKEN="$(cat /home/agent/.cc/gw_token)"
# Bash output over aka-eval's cap is shown as head and tail, the full text saved under /workspace/aka-out/.
[ -x /opt/cc/bin/cap-output ] && export CLAUDE_CODE_SHELL_PREFIX=/opt/cc/bin/cap-output
mkdir -p /tmp/cc
cd /workspace
{invoke}reason=exit; [ $rc -eq 124 ] && reason=wall_clock
unset ANTHROPIC_AUTH_TOKEN
python3 - "$rc" "$reason" <<'EOF'
import json, sys, urllib.request
token = open("/home/agent/.cc/eval_token").read().strip()
req = urllib.request.Request("http://127.0.0.1:8081/done", data=json.dumps({{"exit": int(sys.argv[1]), "reason": sys.argv[2]}}).encode(),
                             headers={{"content-type": "application/json", "authorization": "Bearer " + token}})
urllib.request.urlopen(req, timeout=30).read()
EOF
"""


def home_tar(spec: EpisodeSpec, eval_token: str, prompt: str) -> bytes:
    exports = "\n".join(f"export {k}={json.dumps(v)}" for k, v in claude_env(spec).items())
    common = {"wall": int(spec.wall_s + spec.final_s), "tools": TOOLS, "disallowed": DISALLOWED_TOOLS,
              "max_turns": f"--max-turns {int(spec.max_turns)} " if spec.max_turns > 0 else ""}
    if spec.time_resume:
        invoke = RUN_SH_RESUME.format(**common, wall_s=int(spec.wall_s), max_sessions=TIME_RESUME_MAX_SESSIONS,
                                      min_resume=TIME_RESUME_MIN_S)
    else:
        invoke = RUN_SH_SINGLE.format(**common)
    compacting = compaction_threshold(spec) > 0
    files = {
        ".cc/gw_token": (spec.gateway_token + "\n", 0o600),
        ".cc/eval_token": (eval_token + "\n", 0o600),
        ".cc/prompt.md": (prompt, 0o644),
        ".cc/system_append.md": (system_append(spec), 0o644),
        ".cc/run.sh": (RUN_SH.format(exports=exports, invoke=invoke), 0o755),
        ".claude.json": (json.dumps({"autoCompactEnabled": compacting, "hasCompletedOnboarding": True,
                                     "bypassPermissionsModeAccepted": True, "autoUpdates": False}), 0o644),
        ".claude/settings.json": (json.dumps({"autoCompactEnabled": compacting, "includeCoAuthoredBy": False,
                                              "cleanupPeriodDays": 1}), 0o644),
    }
    if spec.time_resume:
        files[".cc/continue.md"] = (time_budget_continuation(0).replace("About 0 minutes", "About {MINUTES} minutes"),
                                    0o644)
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for directory in (".cc", ".claude"):
            info = tarfile.TarInfo(directory)
            info.type, info.mode = tarfile.DIRTYPE, 0o700
            tar.addfile(info)
        for name, (text, mode) in files.items():
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size, info.mode, info.mtime = len(data), mode, int(time.time())
            tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def stream_metrics(stream: str) -> dict:
    """Turns, tool calls by name and the final result event from Claude Code's stream-json."""
    tools: dict[str, int] = {}
    turns, result, parse_errors = 0, {}, 0
    for line in stream.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            parse_errors += 1
            continue
        if event.get("type") == "assistant":
            turns += 1
            for block in event.get("message", {}).get("content", []) or []:
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    tools[block.get("name", "?")] = tools.get(block.get("name", "?"), 0) + 1
        elif event.get("type") == "result":
            result = {k: event.get(k) for k in ("subtype", "is_error", "num_turns", "duration_ms", "stop_reason")}
    return {"assistant_messages": turns, "tool_calls": tools, "result": result, "stream_parse_errors": parse_errors}


def workspace_diff(original: Path, files: dict[str, str]) -> str:
    out = []
    names = sorted(set(files) | {p.relative_to(original).as_posix() for p in original.rglob("*") if p.is_file()})
    for name in names:
        before = (original / name).read_text(errors="replace") if (original / name).is_file() else ""
        after = files.get(name, "")
        if before != after:
            out.extend(difflib.unified_diff(before.splitlines(True), after.splitlines(True), f"a/{name}", f"b/{name}"))
    text = "".join(out)
    return text if len(text) <= 2_000_000 else text[:2_000_000] + "\n[truncated]\n"


# ---------------------------------------------------------------- episodes


@dataclass
class Episode:
    spec: EpisodeSpec
    status: str = "starting"
    result: dict = field(default_factory=dict)
    finished: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task | None = None
    container: str = ""


class Runner:
    def __init__(self, args):
        self.args = args
        self.docker = Docker(args.docker_concurrency)
        self.client = GraderClient(pool_size=args.grader_pool)
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=args.grader_pool,
                                                          thread_name_prefix="grader")
        self.episodes: dict[str, Episode] = {}
        self.token = Path(args.token_file).read_text().strip() if args.token_file else None
        admin_file = getattr(args, "gateway_admin_token_file", None)
        self.gateway_admin_token = Path(admin_file).read_text().strip() if admin_file else None
        self.sock_root = Path(args.sock_root)
        self.log_root = Path(args.log_root)
        self.denial_log = JsonlLog(self.log_root / "denials.jsonl")
        self.sock_root.mkdir(parents=True, exist_ok=True)
        os.chmod(self.sock_root, 0o711)

    def running(self) -> int:
        return sum(1 for e in self.episodes.values() if not e.finished.is_set())

    def final_probe(self, spec: EpisodeSpec):
        """Reads the gateway's episode status (admin route) for whether the final round has started."""
        if not spec.final_s or not self.gateway_admin_token:
            return None
        url = f"{spec.gateway_url.rstrip('/')}/episodes/{spec.episode}"
        headers = {"authorization": f"Bearer {self.gateway_admin_token}"}

        def probe() -> bool:
            import urllib.request  # noqa: PLC0415

            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=10) as reply:
                return bool((json.loads(reply.read()).get("final_round") or {}).get("active"))

        return probe

    async def api(self, request: cc_http.Request) -> bytes:
        if self.token is not None and not hmac.compare_digest(request.bearer(), self.token):
            return cc_http.json_response(401, {"error": "unauthorized"})
        parts = [p for p in request.path.split("/") if p]
        if parts == ["health"]:
            return cc_http.json_response(200, {"ok": True, "running": self.running(), "capacity": self.args.capacity,
                                               "episodes": len(self.episodes), "grader": self.client.stats.snapshot()})
        if parts == ["episodes"] and request.method == "POST":
            spec = EpisodeSpec.from_json(request.json())
            if not spec.kb and not self.args.image_nokb:
                return cc_http.json_response(400, {"error": "this runner has no /kb-off image (--image-nokb)"})
            if spec.episode in self.episodes:
                return cc_http.json_response(409, {"error": "episode exists"})
            if self.running() >= self.args.capacity:
                return cc_http.json_response(503, {"error": "at capacity", "running": self.running()})
            episode = Episode(spec)
            self.episodes[spec.episode] = episode
            episode.task = asyncio.create_task(self.run_episode(episode))
            return cc_http.json_response(202, {"ok": True, "episode": spec.episode})
        if len(parts) == 2 and parts[0] == "episodes":
            episode = self.episodes.get(parts[1])
            if episode is None:
                return cc_http.json_response(404, {"error": "unknown episode"})
            if request.method == "GET":
                wait = min(float(request.query.get("wait", 0) or 0), 600.0)
                if wait > 0 and not episode.finished.is_set():
                    try:
                        await asyncio.wait_for(episode.finished.wait(), wait)
                    except asyncio.TimeoutError:
                        pass
                body = {"episode": parts[1], "status": episode.status}
                if episode.finished.is_set():
                    body["result"] = episode.result
                    if request.query.get("forget") == "1":
                        self.episodes.pop(parts[1], None)
                return cc_http.json_response(200, body)
            if request.method == "DELETE":
                if episode.task and not episode.finished.is_set():
                    episode.task.cancel()
                return cc_http.json_response(200, {"ok": True})
        return cc_http.json_response(404, {"error": "unknown route"})

    async def run_episode(self, episode: Episode) -> None:
        spec = episode.spec
        name = f"cc_{safe_name(spec.episode)}"
        sock_dir = self.sock_root / safe_name(spec.episode)
        log_dir = self.log_root / safe_name(spec.episode)
        log_dir.mkdir(parents=True, exist_ok=True)
        log = JsonlLog(log_dir / "events.jsonl")
        proxy = EvalProxy(spec, self.client, log, self.pool, retry_delay_s=self.args.retry_delay_s,
                          denial_log=self.denial_log, final_probe=self.final_probe(spec))
        forwarder = GatewayForwarder(spec, log, denial_log=self.denial_log)
        servers = []
        started = time.time()
        reason = "error"
        files: dict[str, str] = {}
        try:
            log("start", spec=spec.public(), node=os.uname().nodename)
            if sock_dir.exists():
                shutil.rmtree(sock_dir)
            sock_dir.mkdir()
            os.chmod(sock_dir, 0o755)
            servers.append(await asyncio.start_unix_server(cc_http.serve(proxy.handle), str(sock_dir / "eval.sock")))
            servers.append(await asyncio.start_unix_server(forwarder, str(sock_dir / "gateway.sock")))
            for sock in ("eval.sock", "gateway.sock"):
                os.chmod(sock_dir / sock, 0o666)
            image = self.args.image if spec.kb else self.args.image_nokb
            args = container_args(name, image, CONTAINER_UID, CONTAINER_UID, fwd_dir=str(sock_dir),
                                  sock_root=str(self.sock_root), labels=container_labels())
            await self.docker.run("rm", "-f", name)
            rc, out, err = await self.docker.run(*args[1:])
            if rc != 0:
                raise RuntimeError(f"docker run failed: {err.decode(errors='replace')[:300]}")
            episode.container = name
            if not spec.kb:
                rc, _, _ = await self.docker.run("exec", name, "test", "!", "-e", "/kb")
                if rc != 0:
                    raise RuntimeError("/kb is present in the /kb-off container")
            workspace = Path(spec.workspace_dir)
            unlimited = all(uncapped(proxy.budgets.get(k)) for k in ("compile", "correctness", "performance"))
            prompt = spec.prompt or build_prompt(workspace, with_kb=spec.kb, wall_s=spec.wall_s,
                                                 max_calls=spec.max_turns, best_graded=spec.track_best,
                                                 unlimited_checks=unlimited, gpu_run=spec.gpu_run,
                                                 compact_at=compaction_threshold(spec), final_round=spec.final_s > 0)
            if spec.time_resume:
                prompt = prompt.rstrip() + TIME_BUDGET_GUIDANCE
            if spec.prompt_suffix:
                prompt = prompt.rstrip() + "\n\n" + spec.prompt_suffix
            for target, data in (("/workspace", workspace_tar(workspace, with_kb=spec.kb)),
                                 ("/home/agent", home_tar(spec, proxy.token, prompt))):
                rc, _, err = await self.docker.run("exec", "-i", name, "tar", "-x", "--no-same-owner", "-C", target,
                                                   stdin=data)
                if rc != 0:
                    raise RuntimeError(f"tar into {target} failed: {err.decode(errors='replace')[:300]}")
            await self.docker.run("exec", "-d", name, "python3", "/opt/cc/uds_relay.py")
            proxy.arm(spec.wall_s + spec.final_s + self.args.wall_grace_s)
            rc, _, err = await self.docker.run("exec", "-d", name, "bash", "/home/agent/.cc/run.sh")
            if rc != 0:
                raise RuntimeError(f"starting claude failed: {err.decode(errors='replace')[:300]}")
            episode.status = "running"
            log("running", setup_s=round(time.time() - started, 2))
            try:
                await asyncio.wait_for(proxy.done.wait(), spec.wall_s + spec.final_s + self.args.wall_grace_s)
                reason = proxy.done_info.get("reason") or "exit"
            except asyncio.TimeoutError:
                reason = "wall_clock_backstop"
            files = await self.collect(name)
        except asyncio.CancelledError:
            reason = "cancelled"
            try:
                files = await asyncio.shield(self.collect(name)) if episode.container else {}
            except Exception:  # noqa: BLE001
                files = {}
        except Exception as exc:  # noqa: BLE001
            reason = "error"
            log("error", error=f"{type(exc).__name__}: {exc}"[:500])
        finally:
            proxy.close()
            for server in servers:
                server.close()
            if episode.container:
                await self.docker.run("rm", "-f", name)
            shutil.rmtree(sock_dir, ignore_errors=True)
        workspace_files = {k[len("workspace/"):]: v for k, v in files.items() if k.startswith("workspace/")}
        stream = files.get("tmp/cc/stream.jsonl", "")
        (log_dir / "stream.jsonl").write_text(stream)
        (log_dir / "claude.stderr.txt").write_text(files.get("tmp/cc/stderr.txt", ""))
        sessions = files.get("tmp/cc/sessions.jsonl", "")
        if sessions:
            (log_dir / "sessions.jsonl").write_text(sessions)
        final_code = solution_code(workspace_files, KERNEL_FILE)
        suffix = Path(KERNEL_FILE).suffix if KERNEL_FILE.endswith(".hip") else ".bundle"
        if final_code is not None:
            (log_dir / f"kernel{suffix}").write_text(final_code)
        try:
            (log_dir / "workspace.diff").write_text(workspace_diff(Path(spec.workspace_dir), workspace_files))
        except OSError:
            pass
        metrics = {"reason": reason, "exit": proxy.done_info.get("exit"), "wall_s": round(time.time() - started, 1),
                   "checks": proxy.metrics(), "gateway_requests": forwarder.requests,
                   "gateway_denials": forwarder.denials, **stream_metrics(stream),
                   "sessions": sum(1 for line in sessions.splitlines() if line.strip()) or 1}
        (log_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
        log("finish", **{k: metrics[k] for k in ("reason", "exit", "wall_s", "gateway_requests", "gateway_denials")})
        log.close()
        ok = reason in ("exit", "wall_clock", "wall_clock_backstop") and final_code is not None
        episode.result = {"ok": ok, "final_code": final_code, "metrics": metrics, "log_dir": str(log_dir),
                          "check_replies": proxy.replies}
        if (best := proxy.best()) is not None:
            (log_dir / f"best_kernel{suffix}").write_text(best[1])
            episode.result["best_code"] = best[1]
        episode.status = "done" if ok else "failed"
        episode.finished.set()

    async def collect(self, name: str) -> dict[str, str]:
        rc, out, _ = await self.docker.run("exec", name, "tar", "-c", "-C", "/", f"--exclude=workspace/{OUTPUT_DIR}",
                                           "workspace", "tmp/cc", timeout=120)
        files = {}
        if not out:
            return files
        try:
            with tarfile.open(fileobj=io.BytesIO(out[:COLLECT_LIMIT])) as tar:
                for member in tar:
                    if member.isfile() and member.size <= 8 * 1024 * 1024:
                        files[member.name.lstrip("./")] = tar.extractfile(member).read().decode(errors="replace")
        except tarfile.TarError:
            pass
        return files


def build_prompt(workspace: Path, *, with_kb: bool = True, wall_s: float = 1200, max_calls: int = 40,
                 best_graded: bool = False, unlimited_checks: bool = False, gpu_run: bool = False,
                 compact_at: int = 0, final_round: bool = False) -> str:
    from cc_prompt import build_prompt as build  # noqa: PLC0415

    return build(workspace, with_kb=with_kb, wall_s=wall_s, max_calls=max_calls, best_graded=best_graded,
                 unlimited_checks=unlimited_checks, gpu_run=gpu_run, compact_at=compact_at, final_round=final_round)


async def amain(args) -> None:
    runner = Runner(args)
    server = await asyncio.start_server(cc_http.serve(runner.api), args.host, args.port)
    logger.info("cc-runner on %s:%s image %s (no-/kb %s) capacity %s", args.host, args.port, args.image,
                args.image_nokb, args.capacity)
    async with server:
        await server.serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=18500)
    parser.add_argument("--image", required=True)
    parser.add_argument("--image-nokb", default=None, help="Pinned image without /kb, for /kb-off episodes.")
    parser.add_argument("--capacity", type=int, default=int(os.environ.get("CC_CONTAINERS_PER_NODE", "32")))
    parser.add_argument("--token-file", default=os.environ.get("CC_RUNNER_TOKEN_FILE"))
    parser.add_argument("--sock-root", default="/tmp/cc-sock")
    parser.add_argument("--log-root", default="/tmp/cc-logs")
    parser.add_argument("--docker-concurrency", type=int, default=4)
    parser.add_argument("--grader-pool", type=int, default=16)
    parser.add_argument("--retry-delay-s", type=float, default=5.0)
    parser.add_argument("--wall-grace-s", type=float, default=90.0)
    parser.add_argument("--gateway-admin-token-file", default=os.environ.get("CC_GATEWAY_ADMIN_TOKEN_FILE"),
                        help="Admin bearer of this node's gateway, read for the final-round state.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    asyncio.run(amain(args))


if __name__ == "__main__":
    main()
