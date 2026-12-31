"""Miles custom agent for Claude Code HIP episodes (plan §3.2, §5.4).

    --custom-generate-function-path hip_cc_agent.generate
    --custom-agent-function-path hip_cc_agent.run
    --custom-rollout-log-function-path hip_cc_agent.log_rollout_metrics

For each episode ``run``

1. waits while the circuit breaker is open (Crusoe pool below the healthy floor),
2. mints a per-episode gateway token and registers the episode with the cc-gateway of the node
   it picks (only the token's sha256 goes to the gateway; the token itself goes to the runner,
   which writes it to the container's tmpfs home),
3. posts the episode to that node's cc-runner and long-polls for the final file,
4. queues the final grade on Crusoe with backoff (30 s, 1, 2, 4, then every 8 min, at most 45 min; each
   attempt ends after 20 min, so a request lost in the pool is retried instead of eating the deadline),
5. returns ``{"reward": score, ...}``; the session server assigns that one reward to every kept
   sample of the episode.

An episode whose runner failed for infrastructure reasons, or whose final grade never came back,
is dropped: ``generate`` marks its samples ABORTED, and Miles' aborted filter drops the group. It
is never scored 0.

One advantage per episode: under session server v2 ``agentic_tool_call.generate`` stamps every
sample of an episode with the input sample's ``rollout_id``, and
``train_data_conversion._normalize_rewards_by_rollout`` normalizes one reward per rollout inside
each prompt group, so an episode with many kept leaves weighs the same as one with a single leaf.
``tests/test_hip_cc_agent.py`` pins that behavior.

Configuration (environment; files only, never secrets):
    CC_NODES_FILE                lines "<runner_url> <gateway_url>", one per node running cc_node.sh
    CC_RUNNER_TOKEN_FILE         0600 bearer for the runners
    CC_GATEWAY_ADMIN_TOKEN_FILE  0600 admin bearer for the gateways
    HIP_SF_URL_FILE, HIP_SANDBOX_TOKEN_FILE   Crusoe relay URLs and grader token
    CC_CONTEXT, CC_MAX_OUT, CC_STOP_MARGIN, CC_MAX_CALLS, CC_WALL_S, CC_CHECKS_CORRECTNESS,
    CC_CHECKS_PERF, CC_CHECKS_COUNTERS, CC_CHECKS_COMPILE, CC_COUNTERS (0/1), CC_KB (0/1; a label's
    "counters"/"kb" overrides it per task, for the Phase 0b cells), CC_SERVED_MODEL,
    CC_HEALTHY_FLOOR, CC_EPISODE_LOG, CC_TRACK_BEST (0/1), CC_CHECKS_UNLIMITED (0/1; lifts the compile,
    correctness and performance caps; a negative CC_CHECKS_* does the same per action), CC_MAX_CALLS <= 0 (no
    model-call cap; the wall clock and context bind)
    FlyDSL RL (flydsl-rl-from-base-plan.md B.3-B.8): CC_FINAL_CALLS (> 0: final submit round with that many calls),
    CC_FINAL_AT_S_LEFT, CC_FINAL_RESERVE_TOKENS, CC_FINAL_OUT_TOKENS, CC_FINAL_CHECKS; CC_REWARD_KERNEL=last (reward
    the last kernel, grade the best one for the log only); CC_REWARD=log (hip_cc_reward; a label's pipeline and
    s_task, else CC_S_TASK_DEFAULT; CC_REWARD=hybrid: hip_cc_reward's roofline hybrid on the better of the final and
    best kernels, times CC_WRONG_FINAL_FACTOR when the final one is wrong; CC_HYBRID_WEIGHTS="0.20,0.10,0.70");
    CC_SCHEDULE_FILE (clock ratchet and call-bonus lambda, hip_cc_schedule;
    CC_VAL_SET names the eval set that gates the clock); CC_CONC_GATE=1 (grader-utilization concurrency cap);
    CC_STEP_LOG (per-step stats jsonl). A label's wall_s / context override the clock and window (fixed-limit evals).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import random
import secrets
import stat
import time
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

import hip_cc_reward
from hip_cc_schedule import ConcurrencyGate, Schedule, pool_utilization
from hip_grader_client import GraderClient, Result

logger = logging.getLogger("hip_cc_agent")

GRADE_BACKOFF_S = (30, 60, 120, 240) + (480,) * 6
GRADE_DEADLINE_S = 45 * 60
# Successful final grades took up to ~21 min under grader congestion; the cap only has to end a lost request.
GRADE_ATTEMPT_S = 20 * 60
RUNNER_POLL_S = 120
DROP_REASONS = ("error", "cancelled")


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def _budgets(env) -> dict:
    """Per-episode check budgets; ``CC_CHECKS_UNLIMITED=1`` lifts the compile, correctness and performance caps
    (None = no cap). Counters keep their budget: they stay gated by ``CC_COUNTERS``."""
    counters = _env_int("CC_CHECKS_COUNTERS", 1)
    if env.get("CC_CHECKS_UNLIMITED", "0") == "1":
        return {"compile": None, "correctness": None, "performance": None, "counters": counters}
    return {"compile": _env_int("CC_CHECKS_COMPILE", 20),
            "correctness": _env_int("CC_CHECKS_CORRECTNESS", 10),
            "performance": _env_int("CC_CHECKS_PERF", 4),
            "counters": counters}


def _read_secret(path: str | None) -> str | None:
    if not path:
        return None
    mode = stat.S_IMODE(os.stat(path).st_mode)
    if mode & 0o077:
        raise RuntimeError(f"{path} must be mode 0600, is {oct(mode)}")
    return Path(path).read_text().strip()


@dataclass
class Config:
    nodes_file: str = ""
    runner_token_file: str | None = None
    gateway_token_file: str | None = None
    served_model: str = "glm-5.3-flash"
    context: int = 131072
    max_out: int = 16384
    stop_margin: int = 4096
    max_calls: int = 40
    wall_s: int = 1200
    budgets: dict = field(default_factory=dict)
    counters: bool = True
    kb: bool = True
    healthy_floor: int = 8
    breaker_probe_s: float = 30.0
    grade_concurrency: int = 64
    episode_log: str | None = None
    track_best: bool = False
    gpu_run: bool = False
    # Claude Code auto-compacts at about this many context tokens (0: off, the episode ends at the window).
    compact_at: int = 0
    # Final submit round (hip_cc_reward / cc_gateway): final_calls > 0 turns it on.
    final_calls: int = 0
    final_s: float = 180.0
    final_reserve: int = 8192
    final_out: int = 8192
    final_checks: int = 1
    # "last": reward the last kernel only and grade the best one for the log; "best_of": the better of the two.
    reward_kernel: str = "best_of"
    # "log": hip_cc_reward.task_reward minus penalties; "hybrid": hip_cc_reward.hybrid_task_reward (log where a
    # label has no usable roofline) minus penalties; "legacy": the grader's score.
    reward: str = "legacy"
    hybrid_weights: tuple[float, float, float] = hip_cc_reward.HYBRID_WEIGHTS
    wrong_final_factor: float = hip_cc_reward.WRONG_FINAL_FACTOR
    s_task_default: float = 2.0
    schedule_file: str | None = None
    concurrency_gate: bool = False

    @classmethod
    def from_env(cls) -> "Config":
        env = os.environ
        return cls(
            nodes_file=env.get("CC_NODES_FILE", ""),
            runner_token_file=env.get("CC_RUNNER_TOKEN_FILE"),
            gateway_token_file=env.get("CC_GATEWAY_ADMIN_TOKEN_FILE"),
            served_model=env.get("CC_SERVED_MODEL", "glm-5.3-flash"),
            context=_env_int("CC_CONTEXT", 131072),
            max_out=_env_int("CC_MAX_OUT", 16384),
            stop_margin=_env_int("CC_STOP_MARGIN", 4096),
            max_calls=_env_int("CC_MAX_CALLS", 40),
            wall_s=_env_int("CC_WALL_S", 1200),
            budgets=_budgets(env),
            counters=env.get("CC_COUNTERS", "1") != "0",
            kb=env.get("CC_KB", "1") != "0",
            healthy_floor=_env_int("CC_HEALTHY_FLOOR", 8),
            grade_concurrency=_env_int("CC_GRADE_CONCURRENCY", 64),
            episode_log=env.get("CC_EPISODE_LOG"),
            track_best=env.get("CC_TRACK_BEST", "0") == "1",
            gpu_run=env.get("CC_GPU_RUN", "0") == "1",
            compact_at=_env_int("CC_COMPACT_AT", 0),
            final_calls=_env_int("CC_FINAL_CALLS", 0),
            final_s=float(env.get("CC_FINAL_AT_S_LEFT", 180)),
            final_reserve=_env_int("CC_FINAL_RESERVE_TOKENS", 8192),
            final_out=_env_int("CC_FINAL_OUT_TOKENS", 8192),
            final_checks=_env_int("CC_FINAL_CHECKS", 1),
            reward_kernel=env.get("CC_REWARD_KERNEL", "best_of"),
            reward=env.get("CC_REWARD", "legacy"),
            hybrid_weights=tuple(float(x) for x in env.get("CC_HYBRID_WEIGHTS", "0.20,0.10,0.70").split(",")),
            wrong_final_factor=float(env.get("CC_WRONG_FINAL_FACTOR", hip_cc_reward.WRONG_FINAL_FACTOR)),
            s_task_default=float(env.get("CC_S_TASK_DEFAULT", 2.0)),
            schedule_file=env.get("CC_SCHEDULE_FILE") or None,
            concurrency_gate=env.get("CC_CONC_GATE", "0") == "1",
        )


@dataclass
class Node:
    runner_url: str
    gateway_url: str
    capacity: int = 0
    in_flight: int = 0
    cooldown_until: float = 0.0


def read_nodes(path: str) -> list[Node]:
    nodes = []
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if len(parts) >= 2 and not line.startswith("#"):
            nodes.append(Node(parts[0].rstrip("/"), parts[1].rstrip("/")))
    return nodes


class Breaker:
    """Stops new episodes while the Crusoe pool reports fewer healthy GPUs than the floor."""

    def __init__(self, client: GraderClient, floor: int, probe_s: float, clock=time.monotonic, gate=None):
        self.client = client
        self.gate = gate
        self.floor = floor
        self.probe_s = probe_s
        self.clock = clock
        self.checked_at = -1e18
        self.healthy: int | None = None
        self.open = False
        self.reason = ""
        self.trips = 0
        self._lock = asyncio.Lock()

    def _evaluate(self, result: Result) -> None:
        was_open = self.open
        if result.kind != "ok":
            self.open, self.reason, self.healthy = True, f"health {result.kind} {result.error}".strip(), None
        else:
            self.healthy, busy = pool_utilization(result.body or {})
            if self.gate is not None:
                self.gate.observe(busy)
            self.open = self.healthy is not None and self.healthy < self.floor
            self.reason = f"healthy {self.healthy} < floor {self.floor}" if self.open else ""
        if self.open and not was_open:
            self.trips += 1
            logger.warning("circuit breaker open: %s", self.reason)
        elif was_open and not self.open:
            logger.warning("circuit breaker closed: healthy %s", self.healthy)

    async def refresh(self, force: bool = False) -> None:
        async with self._lock:
            if not force and self.clock() - self.checked_at < self.probe_s:
                return
            result = await asyncio.to_thread(self.client.call, "GET", "/health")
            self.checked_at = self.clock()
            self._evaluate(result)

    async def wait_closed(self, sleep=asyncio.sleep) -> float:
        waited = 0.0
        await self.refresh()
        while self.open:
            await sleep(self.probe_s)
            waited += self.probe_s
            await self.refresh(force=True)
        return waited


class GradeQueue:
    """Final grades with backoff; ``None`` after the deadline means drop the episode."""

    def __init__(self, client: GraderClient, concurrency: int, backoff=GRADE_BACKOFF_S,
                 deadline_s: float = GRADE_DEADLINE_S, attempt_s: float = GRADE_ATTEMPT_S,
                 sleep=asyncio.sleep, clock=time.monotonic):
        self.client = client
        self.semaphore = asyncio.Semaphore(concurrency)
        self.backoff = backoff
        self.deadline_s = deadline_s
        self.attempt_s = attempt_s
        self.sleep = sleep
        self.clock = clock

    async def grade(self, payload: dict) -> tuple[dict | None, list[dict]]:
        attempts: list[dict] = []
        start = self.clock()
        for attempt in range(len(self.backoff) + 1):
            timeout = max(1.0, min(self.attempt_s, self.deadline_s - (self.clock() - start)))
            async with self.semaphore:
                result = await asyncio.to_thread(self.client.call, "POST", "/grade", payload,
                                                 timeout=timeout, terminal_timeout=True)
            attempts.append({"kind": result.kind, "status": result.status, "error": result.error,
                             "s": round(result.seconds, 2)})
            if result.kind == "ok" and isinstance((result.body or {}).get("score"), (int, float)):
                return result.body, attempts
            if result.kind == "rejected":
                logger.error("final grade rejected for %s: %s %s", payload.get("episode"), result.status,
                             str(result.body)[:300])
                return None, attempts
            if attempt == len(self.backoff):
                break
            remaining = self.deadline_s - (self.clock() - start)
            if remaining <= 0:
                break
            await self.sleep(min(self.backoff[attempt], remaining))
        return None, attempts


class RunnerPool:
    def __init__(self, nodes: list[Node], token: str | None, client: httpx.AsyncClient):
        self.nodes = nodes
        self.token = token
        self.client = client

    def headers(self) -> dict:
        return {"Authorization": f"Bearer {self.token}"} if self.token else {}

    async def _capacity(self, node: Node) -> None:
        if node.capacity:
            return
        try:
            response = await self.client.get(f"{node.runner_url}/health", headers=self.headers(), timeout=10)
            node.capacity = int(response.json().get("capacity", 0))
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning("runner %s health failed: %s", node.runner_url, type(exc).__name__)
            node.cooldown_until = time.monotonic() + 30

    async def acquire(self, spec: dict, register=None, unregister=None, sleep=asyncio.sleep) -> Node:
        """Start ``spec`` on the least-loaded runner with room; waits while all are full.

        ``register(node)`` runs before the episode starts (the container calls the gateway at once);
        ``unregister(node)`` undoes it when that runner turns the episode down."""
        while True:
            now = time.monotonic()
            for node in self.nodes:
                if node.cooldown_until <= now:
                    await self._capacity(node)
            ready = [n for n in self.nodes if n.cooldown_until <= now and n.capacity and n.in_flight < n.capacity]
            random.shuffle(ready)
            ready.sort(key=lambda n: n.in_flight / n.capacity)
            for node in ready:
                node.in_flight += 1
                if register is not None:
                    try:
                        await register(node)
                    except BaseException:
                        node.in_flight -= 1
                        raise
                try:
                    body = {**spec, "gateway_url": node.gateway_url}
                    response = await self.client.post(f"{node.runner_url}/episodes", json=body,
                                                      headers=self.headers(), timeout=30)
                except httpx.HTTPError as exc:
                    response = None
                    node.cooldown_until = time.monotonic() + 30
                    logger.warning("runner %s unreachable: %s", node.runner_url, type(exc).__name__)
                if response is not None and response.status_code == 202:
                    return node
                node.in_flight -= 1
                if unregister is not None:
                    await unregister(node)
                if response is None:
                    continue
                if response.status_code == 503:
                    node.cooldown_until = time.monotonic() + 5
                    continue
                raise RuntimeError(f"runner {node.runner_url} refused episode: {response.status_code} "
                                   f"{response.text[:200]}")
            await sleep(5)

    def release(self, node: Node) -> None:
        node.in_flight = max(0, node.in_flight - 1)

    async def wait(self, node: Node, episode: str) -> dict:
        while True:
            response = await self.client.get(f"{node.runner_url}/episodes/{episode}",
                                             params={"wait": RUNNER_POLL_S, "forget": "1"},
                                             headers=self.headers(), timeout=RUNNER_POLL_S + 30)
            response.raise_for_status()
            body = response.json()
            if "result" in body:
                return body["result"]

    async def cancel(self, node: Node, episode: str) -> None:
        try:
            await self.client.delete(f"{node.runner_url}/episodes/{episode}", headers=self.headers(), timeout=10)
        except httpx.HTTPError:
            pass


class Agent:
    def __init__(self, config: Config, grader: GraderClient | None = None, client: httpx.AsyncClient | None = None):
        self.config = config
        self.client = client or httpx.AsyncClient(
            limits=httpx.Limits(max_connections=512, max_keepalive_connections=128))
        self.grader = grader or GraderClient(pool_size=config.grade_concurrency)
        self.runners = RunnerPool(read_nodes(config.nodes_file), _read_secret(config.runner_token_file), self.client)
        self.gateway_token = _read_secret(config.gateway_token_file)
        self.gate = ConcurrencyGate() if config.concurrency_gate else None
        self.breaker = Breaker(self.grader, config.healthy_floor, config.breaker_probe_s, gate=self.gate)
        self.grades = GradeQueue(self.grader, config.grade_concurrency)
        self.schedule = Schedule(config.schedule_file) if config.schedule_file else None
        self.dropped = 0
        self.in_flight: dict[str, Node] = {}

    async def cancel_all(self) -> int:
        pending = list(self.in_flight.items())
        await asyncio.gather(*(self.runners.cancel(node, episode) for episode, node in pending))
        return len(pending)

    def _gw_headers(self) -> dict:
        return {"Authorization": f"Bearer {self.gateway_token}"} if self.gateway_token else {}

    def _log(self, record: dict) -> None:
        if self.config.episode_log:
            with open(self.config.episode_log, "a") as f:
                f.write(json.dumps(record) + "\n")

    def limits(self, label: dict) -> tuple[int, int]:
        """(wall_s, context) for one episode: a label's own wall_s/context (fixed-limit eval sets), else the
        ratcheted clock when a schedule runs, else the configured clock."""
        wall = label.get("wall_s")
        if wall is None:
            wall = self.schedule.clock_s() if self.schedule is not None else self.config.wall_s
        return int(round(float(wall))), int(label.get("context") or self.config.context)

    def episode_spec(self, episode: str, token: str, label: dict, wall_s: int | None = None,
                     context: int | None = None) -> dict:
        return {
            "episode": episode, "task_id": label["task_id"], "task_version": label["task_version"],
            "workspace_dir": label["workspace_dir"], "gateway_token": token, "model": self.config.served_model,
            "split": label.get("split", "train"), "max_turns": self.config.max_calls,
            "wall_s": self.config.wall_s if wall_s is None else wall_s,
            "max_output_tokens": self.config.max_out, "budgets": self.config.budgets,
            "counters_enabled": bool(label.get("counters", self.config.counters)),
            "kb": bool(label.get("kb", self.config.kb)),
            "track_best": self.config.track_best,
            "gpu_run": self.config.gpu_run,
            "context_tokens": self.config.context if context is None else context, "compact_at": self.config.compact_at,
            "final_s": self.config.final_s if self.config.final_calls > 0 else 0.0,
            "final_checks": self.config.final_checks,
        }

    def episode_reward(self, label: dict, grade: dict, code: str, gateway: dict, factor: float = 1.0) -> dict:
        """B.3 terms for one graded kernel; ``reward`` excludes the group call bonus. ``factor`` scales r_task
        (the hybrid's wrong-final factor)."""
        correct, speedup = bool(grade.get("correct")), grade.get("speedup")
        speedup = float(speedup) if isinstance(speedup, (int, float)) else None
        pipeline = hip_cc_reward.pipeline_of(label)
        s_task = float(label.get("s_task") or self.config.s_task_default)
        formula, progress = "log", None
        roof = hip_cc_reward.usable_roofline(label) if self.config.reward == "hybrid" else None
        times = hip_cc_reward.case_times(grade) if roof is not None and correct else {}
        if roof is not None and correct:
            progress = hip_cc_reward.roofline_progress(times, roof)
        if roof is not None and (not correct or progress is not None):
            formula = "hybrid"
            r_task = hip_cc_reward.hybrid_task_reward(correct, speedup, progress or 0.0, self.config.hybrid_weights)
            slope = hip_cc_reward.hybrid_log_slope(times, roof, self.config.hybrid_weights) if correct else 0.0
        else:
            r_task = hip_cc_reward.task_reward(correct, speedup, pipeline, s_task)
            slope = hip_cc_reward.log_slope(correct, speedup, pipeline, s_task)
        r_task *= factor
        penalty, invalid = hip_cc_reward.penalties(grade, code, gateway)
        terms = {"r_task": round(r_task, 6), "penalty": round(penalty, 4), "invalid": invalid,
                 "slope": round(slope * factor, 6), "pipeline": pipeline, "s_task": s_task,
                 "legacy_score": round(hip_cc_reward.legacy_score(speedup), 6), "reward": round(r_task - penalty, 6)}
        if self.config.reward == "hybrid":
            terms.update(formula=formula, factor=factor,
                         progress=None if progress is None else round(progress, 6),
                         catch_up=round(hip_cc_reward.catch_up(speedup), 6) if correct else 0.0)
        return terms

    async def run(self, base_url: str, label: dict) -> dict:
        if self.gate is None:
            return await self._run(base_url, label)
        gate_started = time.time()
        await self.gate.acquire()
        try:
            return await self._run(base_url, label, gate_wait_s=time.time() - gate_started)
        finally:
            await self.gate.release()

    async def _run(self, base_url: str, label: dict, gate_wait_s: float = 0.0) -> dict:
        started = time.time()
        waited = await self.breaker.wait_closed()
        task = label["task_id"].rsplit("/", 1)[-1][:40]
        episode = f"{task}-{secrets.token_hex(6)}"
        token = secrets.token_urlsafe(32)
        wall_s, context = self.limits(label)
        spec = self.episode_spec(episode, token, label, wall_s, context)
        record: dict[str, Any] = {"episode": episode, "task_id": label["task_id"], "split": spec["split"],
                                  "breaker_wait_s": waited, "gate_wait_s": round(gate_wait_s, 1),
                                  "wall_limit_s": wall_s, "context_limit": context, "started": round(started, 1)}
        for key in ("hip_cc_group", "hip_cc_eval"):
            if key in label:
                record[key.removeprefix("hip_cc_")] = label[key]
        node = None
        result: dict | None = None
        gateway: dict = {}
        try:
            registration = {"episode": episode, "token_sha256": hashlib.sha256(token.encode()).hexdigest(),
                            "session_url": base_url, "model": self.config.served_model,
                            "context": context, "max_out": self.config.max_out,
                            "stop_margin": self.config.stop_margin, "max_calls": self.config.max_calls,
                            "wall_s": float(wall_s), "compact_at": self.config.compact_at}
            if self.config.final_calls > 0:
                registration.update(final_calls=self.config.final_calls, final_s=self.config.final_s,
                                    final_reserve=self.config.final_reserve, final_out=self.config.final_out)
            if "implemented" in label:
                registration["implemented"] = bool(label["implemented"])
            for key in ("seed_mode", "seed_kind"):
                if label.get(key):
                    registration[key] = label[key]

            async def register(target: Node) -> None:
                response = await self.client.post(f"{target.gateway_url}/episodes", json=registration,
                                                  headers=self._gw_headers(), timeout=30)
                if response.status_code != 200:
                    raise RuntimeError(f"gateway register failed: {response.status_code} {response.text[:200]}")

            async def unregister(target: Node) -> None:
                try:
                    await self.client.delete(f"{target.gateway_url}/episodes/{episode}", headers=self._gw_headers(),
                                             timeout=30)
                except httpx.HTTPError:
                    pass

            node = await self.runners.acquire(spec, register, unregister)
            self.in_flight[episode] = node
            record["node"] = urllib.parse.urlsplit(node.runner_url).hostname
            result = await self.runners.wait(node, episode)
        except asyncio.CancelledError:
            if node is not None:
                await asyncio.shield(self.runners.cancel(node, episode))
            raise
        except Exception as exc:  # noqa: BLE001
            record["error"] = f"{type(exc).__name__}: {exc}"[:300]
            if node is not None:
                await self.runners.cancel(node, episode)
        finally:
            if node is not None:
                self.in_flight.pop(episode, None)
                self.runners.release(node)
                try:
                    response = await self.client.delete(f"{node.gateway_url}/episodes/{episode}",
                                                        headers=self._gw_headers(), timeout=30)
                    gateway = response.json() if response.status_code == 200 else {}
                except (httpx.HTTPError, ValueError):
                    gateway = {}
        metrics = (result or {}).get("metrics", {})
        record.update({"gateway": gateway, "runner": {k: metrics.get(k) for k in
                                                        ("reason", "exit", "wall_s", "checks", "gateway_requests",
                                                         "gateway_denials", "assistant_messages", "tool_calls")},
                       "log_dir": (result or {}).get("log_dir"),
                       "check_replies": (result or {}).get("check_replies") or []})
        reason = metrics.get("reason")
        if result is None or reason in DROP_REASONS:
            return self._drop(record, f"runner:{reason or 'no_result'}", started)
        code = result.get("final_code") or ""
        best_code = result.get("best_code")
        if best_code == code:
            best_code = None

        def payload(name: str, text: str) -> dict:
            return {"episode": name, "task_id": label["task_id"], "task_version": label["task_version"], "code": text}

        if best_code is None:
            (grade, attempts), best = await self.grades.grade(payload(episode, code)), (None, [])
        else:
            (grade, attempts), best = await asyncio.gather(self.grades.grade(payload(episode, code)),
                                                           self.grades.grade(payload(f"{episode}-best", best_code)))
        record["grade_attempts"] = attempts
        if grade is None:
            return self._drop(record, "final_grade_unavailable", started)
        fields = ("compiled", "correct", "audit", "method_consistent", "speedup", "score")
        graded = "final"
        record["grade_reply"] = grade
        last_only = self.config.reward_kernel == "last"
        shaped = self.config.reward in ("log", "hybrid")
        hybrid = self.config.reward == "hybrid"
        factor = 1.0 if not hybrid or grade.get("correct") else self.config.wrong_final_factor
        best_terms = None
        if best_code is not None:
            record["grade_final"] = {k: grade.get(k) for k in fields}
            record["best_grade_attempts"] = best[1]
            if best[0] is not None:
                record["grade_best"] = {k: best[0].get(k) for k in fields}
                record["grade_best_reply"] = best[0]
                if shaped:
                    best_terms = self.episode_reward(label, best[0], best_code, gateway, factor)
                if hybrid:
                    final_r = self.episode_reward(label, grade, code, gateway, factor)["r_task"]
                    if not last_only and best_terms["r_task"] > final_r:
                        grade, graded = best[0], "best"
                elif not last_only and float(best[0]["score"]) > float(grade["score"]):
                    grade, graded = best[0], "best"
        graded_code = best_code if graded == "best" else code
        terms = self.episode_reward(label, grade, graded_code, gateway, factor) if shaped else None
        score = terms["reward"] if terms is not None else float(grade["score"])
        if terms is not None:
            # Last-vs-best gap (C): the logged-only best grade against the rewarded last one, in r_task.
            terms["best_r_task"] = best_terms["r_task"] if best_terms is not None else terms["r_task"]
            terms["gap"] = round(max(0.0, terms["best_r_task"] - terms["r_task"]), 6)
            record["reward_terms"] = terms
        final_round = gateway.get("final_round") or {}
        record.update({"grade": {k: grade.get(k) for k in fields}, "graded": graded,
                       "reward": score, "wall_s": round(time.time() - started, 1)})
        self._log(record)
        checks = (metrics.get("checks") or {}).get("used", {})
        out = {
            "reward": score,
            "hip_cc_episode": episode,
            "hip_cc_stop": gateway.get("stop_reason") or reason,
            "hip_cc_calls": gateway.get("calls"),
            "hip_cc_output_tokens": gateway.get("output_tokens"),
            "hip_cc_tok_s": gateway.get("tok_s"),
            "hip_cc_compiled": bool(grade.get("compiled")),
            "hip_cc_correct": bool(grade.get("correct")),
            "hip_cc_speedup": grade.get("speedup"),
            "hip_cc_graded": graded,
            "hip_cc_grade_reply": grade,
            "hip_cc_checks": checks,
            "hip_cc_denials": metrics.get("gateway_denials", 0),
            "hip_cc_wall_limit_s": wall_s,
            "hip_cc_final_trigger": final_round.get("trigger"),
            "hip_cc_cap_hits": gateway.get("cap_hits"),
        }
        if terms is not None:
            out.update({"hip_cc_r_task": terms["r_task"], "hip_cc_penalty": terms["penalty"],
                        "hip_cc_slope": terms["slope"],
                        "hip_cc_invalid": terms["invalid"], "hip_cc_best_r_task": terms["best_r_task"],
                        "hip_cc_gap": terms["gap"],
                        "hip_cc_submitted": bool(((metrics.get("checks") or {}).get("final_round") or {})
                                                 .get("submitted"))})
        return out

    def _drop(self, record: dict, why: str, started: float) -> dict:
        self.dropped += 1
        record.update({"dropped": why, "wall_s": round(time.time() - started, 1)})
        logger.warning("dropping episode %s: %s", record["episode"], why)
        self._log(record)
        return {"reward": None, "hip_cc_episode": record["episode"], "hip_cc_dropped": why}


_AGENT: Agent | None = None


def get_agent() -> Agent:
    global _AGENT
    if _AGENT is None:
        _AGENT = Agent(Config.from_env())
    return _AGENT


def _as_dict(value: Any) -> dict:
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value.strip().startswith("{"):
        try:
            return json.loads(value)
        except ValueError:
            return {}
    return {}


async def run(base_url: str, prompt: Any, request_kwargs: dict | None = None, metadata: dict | None = None,
              **kwargs: Any) -> dict:
    label = {**_as_dict(prompt), **(metadata or {})}
    return await get_agent().run(base_url, label)


async def generate(fn_input):
    """Merge the jsonl label into metadata, run the session-traced episode, then drop failed episodes."""
    from miles.rollout.generate_hub.agentic_tool_call import generate as agentic_generate
    from miles.utils.types import Sample

    sample = fn_input.sample
    sample.metadata = {**_as_dict(getattr(sample, "label", None)), **_as_dict(getattr(sample, "metadata", None)),
                       "hip_cc_group": sample.group_index, "hip_cc_eval": bool(fn_input.evaluation)}
    output = await agentic_generate(fn_input)
    samples = output.samples if isinstance(output.samples, list) else [output.samples]
    for s in samples:
        meta = s.metadata or {}
        if meta.get("hip_cc_dropped") or s.reward is None:
            s.status = Sample.Status.ABORTED
    return output


def _add_arguments(parser):
    from miles.rollout.generate_hub.agentic_tool_call import generate as agentic_generate

    agentic_generate.add_arguments(parser)


generate.add_arguments = _add_arguments


def log_rollout_metrics(rollout_id, args, samples, rollout_extra_metrics, rollout_time) -> bool:
    """Print per-step episode stats; Miles' default logging still runs."""
    episodes: dict[str, dict] = {}
    rewards_by_episode: dict[str, float] = {}
    for s in samples:
        meta = s.metadata or {}
        if "hip_cc_episode" in meta:
            episodes.setdefault(meta["hip_cc_episode"], meta)
            if isinstance(s.reward, (int, float)):
                rewards_by_episode.setdefault(meta["hip_cc_episode"], float(s.reward))
    if episodes:
        metas = list(episodes.values())
        stops: dict[str, int] = {}
        for m in metas:
            stops[str(m.get("hip_cc_stop"))] = stops.get(str(m.get("hip_cc_stop")), 0) + 1
        n = len(metas)
        rewards = list(rewards_by_episode.values())
        stats = {
            "episodes": n,
            "episode_reward_mean": round(sum(rewards) / len(rewards), 4) if rewards else None,
            "samples_per_episode": round(len(samples) / n, 2),
            "compiled": sum(bool(m.get("hip_cc_compiled")) for m in metas) / n,
            "correct": sum(bool(m.get("hip_cc_correct")) for m in metas) / n,
            "graded_best": sum(m.get("hip_cc_graded") == "best" for m in metas) / n,
            "denials": sum(int(m.get("hip_cc_denials") or 0) for m in metas),
            "stop": {k: v / n for k, v in sorted(stops.items())},
        }
        stats.update(_step_terms(metas))
        if _AGENT is not None:
            stats.update({"dropped_total": _AGENT.dropped, "breaker_trips": _AGENT.breaker.trips,
                          "breaker_open": _AGENT.breaker.open})
            if _AGENT.gate is not None:
                stats.update({"concurrency_limit": _AGENT.gate.limit, "grader_util_1h": _AGENT.gate.utilization()})
            if _AGENT.schedule is not None:
                stats["clock_s"] = round(_AGENT.schedule.on_step(rollout_id, stats.get("clock_stop_rate")), 1)
                stats["bonus_lambda"] = round(_AGENT.schedule.lam(rollout_id), 5)
        print(f"hip_cc {rollout_id}: {json.dumps(stats)}", flush=True)
        if path := os.environ.get("CC_STEP_LOG"):
            with open(path, "a") as f:
                f.write(json.dumps({"rollout_id": rollout_id, "time": round(time.time(), 1), **stats}) + "\n")
    return False


def _mean(values: list) -> float | None:
    values = [float(v) for v in values if isinstance(v, (int, float))]
    return round(sum(values) / len(values), 5) if values else None


def _step_terms(metas: list[dict]) -> dict:
    """Reward terms, final-round outcomes and the last-vs-best gap (plan C) over one step's episodes."""
    n = len(metas)
    forced = [m for m in metas if m.get("hip_cc_final_trigger")]
    out = {
        "r_task_mean": _mean([m.get("hip_cc_r_task") for m in metas]),
        "best_r_task_mean": _mean([m.get("hip_cc_best_r_task") for m in metas]),
        "gap_mean": _mean([m.get("hip_cc_gap") for m in metas]),
        "penalty_mean": _mean([m.get("hip_cc_penalty") for m in metas]),
        "invalid": sum(bool(m.get("hip_cc_invalid")) for m in metas) / n,
        "bonus_mean": _mean([m.get("hip_cc_bonus") for m in metas]),
        "calls_mean": _mean([m.get("hip_cc_calls") for m in metas]),
        "cap_hits_per_call": (round(sum(int(m.get("hip_cc_cap_hits") or 0) for m in metas)
                                    / max(1, sum(int(m.get("hip_cc_calls") or 0) for m in metas)), 4)),
        "forced": len(forced) / n,
        "clock_stop_rate": sum(m.get("hip_cc_final_trigger") == "wall_clock" for m in metas) / n,
        "context_stop_rate": sum(m.get("hip_cc_final_trigger") == "context" for m in metas) / n,
    }
    if forced:
        out["forced_submitted"] = sum(bool(m.get("hip_cc_submitted")) for m in forced) / len(forced)
        out["forced_correct"] = sum(bool(m.get("hip_cc_correct")) for m in forced) / len(forced)
        # Forced episodes that ended incorrect after an earlier correct kernel (the gap alarm's second leg).
        out["forced_lost_correct"] = sum((m.get("hip_cc_best_r_task") or 0) > 0 and not m.get("hip_cc_correct")
                                         for m in forced) / len(forced)
    return out


def summarize_eval(data: dict) -> dict[str, dict]:
    """Per eval set, one row per episode (an episode can have several kept samples); dropped episodes
    are counted but left out of the means, as in the Phase 0 baselines."""
    out = {}
    for name, entry in data.items():
        episodes: dict[str, dict] = {}
        aborted_without_episode = set()
        for s in entry.get("samples") or []:
            meta = s.metadata or {}
            key = meta.get("hip_cc_episode")
            if key is None:
                aborted_without_episode.add(s.index)
                continue
            row = episodes.setdefault(key, {"reward": None, "dropped": bool(meta.get("hip_cc_dropped")),
                                            "correct": bool(meta.get("hip_cc_correct")),
                                            "compiled": bool(meta.get("hip_cc_compiled")),
                                            "r_task": meta.get("hip_cc_r_task"),
                                            "best_r_task": meta.get("hip_cc_best_r_task")})
            if not row["dropped"] and isinstance(s.reward, (int, float)):
                row["reward"] = float(s.reward)
        graded = [r for r in episodes.values() if not r["dropped"] and r["reward"] is not None]
        n = len(graded)
        out[name] = {
            "episodes": len(episodes) + len(aborted_without_episode),
            "graded": n,
            "dropped": len(episodes) + len(aborted_without_episode) - n,
            "mean_reward": round(sum(r["reward"] for r in graded) / n, 4) if n else None,
            "correct": round(sum(r["correct"] for r in graded) / n, 4) if n else None,
            "reward_gt0": round(sum(r["reward"] > 0 for r in graded) / n, 4) if n else None,
            "r_task": _mean([r["r_task"] for r in graded]),
            "best_r_task": _mean([r["best_r_task"] for r in graded]),
        }
    return out


def log_eval_metrics(rollout_id, args, data, extra_metrics) -> bool:
    """--custom-eval-rollout-log-function-path: episode-level eval summary to CC_EVAL_LOG; Miles' default
    eval logging still runs."""
    summary = summarize_eval(data)
    record = {"rollout_id": rollout_id, "time": round(time.time(), 1), "sets": summary}
    val = summary.get(os.environ.get("CC_VAL_SET", "val"))
    if val is not None and _AGENT is not None and _AGENT.schedule is not None:
        _AGENT.schedule.on_eval(rollout_id, val.get("r_task"))
        record["schedule"] = {k: _AGENT.schedule.state[k] for k in ("clock_s", "gate_open")}
    print(f"hip_cc eval {rollout_id}: {json.dumps(summary)}", flush=True)
    if path := os.environ.get("CC_EVAL_LOG"):
        with open(path, "a") as f:
            f.write(json.dumps(record) + "\n")
    return False


async def abort(args) -> None:
    """Oversampling abort: stop every in-flight container; those episodes then drop."""
    if _AGENT is not None:
        cancelled = await _AGENT.cancel_all()
        logger.info("abort: cancelled %d in-flight episodes", cancelled)
