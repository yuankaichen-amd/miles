"""cc-gateway: Claude Code (Anthropic Messages) -> Miles session server v2 (plan §2.1, §2.4).

Every Claude Code container gets ANTHROPIC_BASE_URL=<gateway>/e/<episode> and a
per-episode bearer token. The gateway

* authenticates the episode token (only its sha256 is stored),
* normalizes each request identically (drops thinking, output_config, betas,
  context_management, metadata and every cache_control; turns
  ``is_error: true`` tool results into plain results starting with "Error:";
  rejects images),
* routes background-model calls (any model other than the served one) to an
  unrecorded stub,
* enforces the per-episode budgets: model calls, the per-call output clamp
  ``min(max_out, W - input - 256)``, the stop rule (input above W - margin ends
  the episode with a synthetic, unrecorded end_turn) and the wall clock,
* caps reasoning per call (``reasoning_cap``): a reply cut off at the cap, or
  cut off inside its reasoning at max_out, is not handed to Claude Code (which
  drops a thinking-only reply and asks again from scratch). The gateway asks
  again itself, with the cut-off reasoning carried in a harness note on the last
  user turn, up to ``continue_max`` times per turn. With ``cap_continue=inplace``
  a reply cut inside its reasoning is instead continued in place: the same
  messages are sent again ending with the cut reply as an assistant prefill, the
  session server closes the reasoning (``</think>``) and the model goes on with
  a tool call or text, so the call extends the cut one (no fork in the session
  tree); a continuation that is cut again falls back to the note,
* appends a harness note with the time and calls left to the last user turn,
* forwards to ``<session_url>/v1/messages`` and logs every request and reply.

Harness notes change the history the session server sees, so each one is
recorded under (position, sha of the client's history before it) and applied
again to that user turn in every later request: the session tree only ever sees
one consistent history (in note mode the cut-off reply stays a leaf and the
retry is its sibling; the session server extends a truncated node only with
its in-place continuation).

Admin routes (``/episodes``) need the admin token from ``--admin-token-file``;
containers only ever see ``/e/<episode>/...`` through the forwarder.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import hashlib
import hmac
import json
import logging
import os
import re
import time
import uuid
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

logger = logging.getLogger("cc_gateway")

DROPPED_TOP_LEVEL = ("thinking", "output_config", "betas", "context_management", "metadata", "effort")
STOP_REASONS = ("context_limit", "max_calls", "wall_clock", "final_round_done")
CAP_CONTINUE_MODES = ("note", "inplace")
# Top-level user media ends the request; the same media inside tool output becomes a text placeholder.
REJECTED_BLOCKS = ("image", "document")
TEXT_ONLY_BLOCKS = ("tool_reference", "search_result")


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class TokenCounter:
    """Prompt-size estimate for the stop rule and the clamp: exact with a tokenizer, else chars/3."""

    def __init__(self, tokenizer_path: str | None):
        self.tokenizer = None
        if tokenizer_path:
            from transformers import AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self.tokenizer is not None:
            return len(self.tokenizer.encode(text, add_special_tokens=False))
        return (len(text) + 2) // 3


def _strip_cache_control(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_cache_control(v) for k, v in obj.items() if k != "cache_control"}
    if isinstance(obj, list):
        return [_strip_cache_control(v) for v in obj]
    return obj


class RequestRejected(ValueError):
    pass


def normalize_request(body: dict) -> tuple[dict, dict]:
    """The canonical request sent upstream, and counters of what was changed."""
    stats = {"dropped_fields": [], "is_error_results": 0, "dropped_blocks": 0, "replaced_blocks": 0}
    out = {k: v for k, v in body.items() if k not in DROPPED_TOP_LEVEL}
    stats["dropped_fields"] = sorted(k for k in body if k in DROPPED_TOP_LEVEL)
    out = _strip_cache_control(out)
    if isinstance(out.get("system"), list):
        # The billing header carries a per-build hash; it is client metadata, not prompt.
        out["system"] = [b for b in out["system"] if b.get("type") == "text"
                         and not b.get("text", "").startswith("x-anthropic-billing-header:")]
    messages = []
    for message in out.get("messages", []):
        content = message.get("content")
        if isinstance(content, list):
            blocks = []
            for block in content:
                kind = block.get("type")
                if kind in REJECTED_BLOCKS:
                    raise RequestRejected(f"{kind} content is not supported")
                if kind in TEXT_ONLY_BLOCKS:
                    block = {"type": "text", "text": _placeholder(block)}
                    stats["replaced_blocks"] += 1
                if kind == "tool_result" and isinstance(block.get("content"), list):
                    block = _text_only_tool_result(block, stats)
                if kind == "redacted_thinking":
                    stats["dropped_blocks"] += 1
                    continue
                if kind == "thinking":
                    block = {k: v for k, v in block.items() if k != "signature"}
                    if message.get("role") != "assistant":
                        stats["dropped_blocks"] += 1
                        continue
                if kind == "tool_result" and block.get("is_error"):
                    block = _plain_error_result(block)
                    stats["is_error_results"] += 1
                elif kind == "tool_result" and "is_error" in block:
                    block = {k: v for k, v in block.items() if k != "is_error"}
                blocks.append(block)
            message = {**message, "content": blocks}
        messages.append(message)
    out["messages"] = messages
    if "tools" in out:
        out["tools"] = [t for t in out["tools"] if "input_schema" in t]
    return out, stats


def _placeholder(block: dict) -> str:
    if block.get("type") == "tool_reference":
        return f"Tool loaded: {block.get('tool_name', '')}"
    if block.get("type") == "search_result":
        texts = [b.get("text", "") for b in block.get("content") or [] if isinstance(b, dict)]
        return "\n".join([block.get("title", ""), block.get("source", ""), *texts]).strip()
    return f"[{block.get('type')} content omitted: not supported by this endpoint]"


def _text_only_tool_result(block: dict, stats: dict) -> dict:
    """Tool output (e.g. Read on a PNG) may carry media; the model only sees text placeholders."""
    parts = []
    for part in block["content"]:
        if isinstance(part, dict) and part.get("type") != "text":
            part = {"type": "text", "text": _placeholder(part)}
            stats["replaced_blocks"] += 1
        parts.append(part)
    return {**block, "content": parts}


def _plain_error_result(block: dict) -> dict:
    block = {k: v for k, v in block.items() if k != "is_error"}
    content = block.get("content")
    if content is None or isinstance(content, str):
        text = content or ""
        block["content"] = text if text.startswith("Error:") else f"Error: {text}"
    else:
        content = list(content)
        for index, part in enumerate(content):
            if part.get("type") == "text":
                text = part.get("text", "")
                content[index] = {**part, "text": text if text.startswith("Error:") else f"Error: {text}"}
                break
        else:
            content.insert(0, {"type": "text", "text": "Error:"})
        block["content"] = content
    return block


def request_text(body: dict) -> str:
    """Everything that becomes prompt tokens, flattened (used only for size estimates)."""
    parts = []
    system = body.get("system")
    if isinstance(system, str):
        parts.append(system)
    elif isinstance(system, list):
        parts += [b.get("text", "") for b in system]
    for tool in body.get("tools") or []:
        parts.append(json.dumps(tool, separators=(",", ":")))
    for message in body.get("messages", []):
        parts.append(_message_text(message))
    return "\n".join(parts)


def _message_text(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    parts = []
    for block in content or []:
        kind = block.get("type")
        if kind == "text":
            parts.append(block.get("text", ""))
        elif kind == "thinking":
            parts.append(block.get("thinking", ""))
        elif kind == "tool_use":
            parts.append(json.dumps(block.get("input", {}), separators=(",", ":")) + block.get("name", ""))
        elif kind == "tool_result":
            inner = block.get("content")
            parts.append(inner if isinstance(inner, str) else
                         "\n".join(b.get("text", "") for b in inner or [] if isinstance(b, dict)))
    return "\n".join(parts)


@dataclass
class Episode:
    episode: str
    token_sha256: str
    session_url: str
    model: str
    context: int = 131072
    max_out: int = 16384
    stop_margin: int = 4096
    max_calls: int = 40
    wall_s: float = 1200.0
    reasoning_cap: int = 8192
    continue_max: int = 2
    # "note": retry a cut reply with its reasoning in a harness note on the last user turn (forks the session tree);
    # "inplace": continue a reply cut inside its reasoning as an assistant prefill. cap_continue_out caps the in-place
    # continuation's output (0: the reasoning cap, like a note retry).
    cap_continue: str = "note"
    cap_continue_out: int = 0
    reminders: bool = True
    # Whether the workspace starts from an implemented kernel; None takes CC_KERNEL_IMPLEMENTED. Set per episode
    # when one run mixes from-scratch and implemented tasks (aka13).
    implemented: bool | None = None
    # A seeded FlyDSL episode (label seed_mode/seed_kind): "optimize" or "repair", and for repair the seed's failure
    # kind (compile, runtime, numeric). Only the end-of-turn nudge reads them.
    seed_mode: str | None = None
    seed_kind: str | None = None
    # The context size at which Claude Code auto-compacts (0: auto-compact is off); only shown in reminders.
    compact_at: int = 0
    # Final submit round (final_calls > 0): instead of ending the episode at the wall clock, the call cap or the
    # context window, the gateway tells the model to put its best kernel in solution/ and gives it final_calls more
    # calls, final_out output tokens and final_s seconds. It starts final_s before the wall clock, at the call cap, or
    # once the input passes context - stop_margin - final_reserve; the context stop stays as the backstop.
    final_calls: int = 0
    final_reserve: int = 8192
    final_out: int = 8192
    final_s: float = 180.0
    final_at: float | None = None
    final_trigger: str | None = None
    final_call0: int = 0
    final_output_tokens: int = 0
    final_key: tuple | None = None
    # Replies cut at the full max_out cap (not the reasoning cap), and replies that are mostly repetition.
    cap_hits: int = 0
    degenerate: int = 0
    created: float = field(default_factory=time.time)
    calls: int = 0
    stub_calls: int = 0
    rejected: int = 0
    upstream_errors: dict = field(default_factory=dict)
    stop_reason: str | None = None
    last_input_tokens: int = 0
    last_output_tokens: int = 0
    last_message_count: int = 0
    last_messages_sha: str | None = None
    last_prompt_tokens_est: int = 0
    max_input_tokens: int = 0
    output_tokens: int = 0
    model_s: float = 0.0
    tool_uses: int = 0
    stop_reasons: dict = field(default_factory=dict)
    first_messages_sha: str | None = None
    roots: int = 0
    continuations: int = 0
    inplace_continuations: int = 0
    nudges: int = 0
    notes: dict = field(default_factory=dict)
    carry: dict = field(default_factory=dict)
    compactions: list = field(default_factory=list)
    # Sticky across compactions, which drop the tool calls that _edited and _progress look for.
    edited: bool = False
    progress: dict = field(default_factory=dict)
    log: Any = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def calls_exhausted(self) -> bool:
        """A negative max_calls means no cap on model calls; in the final round only its own calls count."""
        if self.final_at is not None:
            return self.calls - self.final_call0 >= self.final_calls
        return 0 <= self.max_calls <= self.calls

    def starts_implemented(self) -> bool:
        return KERNEL_IMPLEMENTED if self.implemented is None else bool(self.implemented)

    def final_enabled(self) -> bool:
        return self.final_calls > 0

    def final_round_over(self) -> bool:
        return self.final_at is not None and (self.calls_exhausted() or time.time() - self.final_at > self.final_s
                                              or self.final_output_tokens >= self.final_out)

    def final_summary(self) -> dict:
        return {"active": self.final_at is not None, "trigger": self.final_trigger,
                "elapsed_s": round(time.time() - self.final_at, 1) if self.final_at is not None else None,
                "calls": self.calls - self.final_call0 if self.final_at is not None else 0,
                "output_tokens": self.final_output_tokens}

    def summary(self) -> dict:
        return {
            "episode": self.episode, "calls": self.calls, "stub_calls": self.stub_calls, "rejected": self.rejected,
            "upstream_errors": self.upstream_errors, "stop_reason": self.stop_reason,
            "max_input_tokens": self.max_input_tokens, "output_tokens": self.output_tokens,
            # model_s includes queueing and prefill, so tok_s is the rate the episode's wall clock saw.
            "model_s": round(self.model_s, 1),
            "tok_s": round(self.output_tokens / self.model_s, 2) if self.model_s else None,
            "tool_uses": self.tool_uses, "stop_reasons": self.stop_reasons, "roots_est": self.roots,
            "continuations": self.continuations, "inplace_continuations": self.inplace_continuations,
            "cap_continue": self.cap_continue, "nudges": self.nudges,
            "compactions": len(self.compactions), "compaction_events": self.compactions,
            "wall_s": round(time.time() - self.created, 1), "final_round": self.final_summary(),
            "cap_hits": self.cap_hits, "degenerate": self.degenerate,
        }


class Gateway:
    def __init__(self, args):
        self.args = args
        self.admin_token = Path(args.admin_token_file).read_text().strip() if args.admin_token_file else None
        self.episodes: dict[str, Episode] = {}
        self.counter = TokenCounter(args.tokenizer)
        self.log_dir = Path(args.log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.client = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=10.0, read=args.upstream_read_timeout, write=60.0, pool=60.0),
            limits=httpx.Limits(max_connections=1024, max_keepalive_connections=256),
        )

    # ---------- admin ----------
    def _admin_ok(self, request: Request) -> bool:
        if self.admin_token is None:
            return True
        supplied = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
        return hmac.compare_digest(supplied, self.admin_token)

    async def register(self, request: Request) -> Response:
        if not self._admin_ok(request):
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        body = await request.json()
        token = body.pop("token", None)
        token_sha = body.pop("token_sha256", None) or (sha256(token) if token else None)
        if not token_sha or not body.get("episode") or not body.get("session_url"):
            return JSONResponse({"error": "episode, session_url and token(_sha256) are required"}, status_code=400)
        known = {f for f in Episode.__dataclass_fields__ if f not in ("token_sha256",)}
        params = {k: v for k, v in body.items() if k in known}
        params.setdefault("model", self.args.served_model)
        for name in ("reasoning_cap", "continue_max", "reminders", "cap_continue", "cap_continue_out"):
            if getattr(self.args, name, None) is not None:
                params.setdefault(name, getattr(self.args, name))
        if params.get("cap_continue", "note") not in CAP_CONTINUE_MODES:
            return JSONResponse({"error": f"cap_continue must be one of {CAP_CONTINUE_MODES}"}, status_code=400)
        episode = Episode(token_sha256=token_sha, **params)
        episode.log = (self.log_dir / f"{_safe(episode.episode)}.jsonl").open("a", buffering=1)
        self.episodes[episode.episode] = episode
        self._log(episode, {"event": "register", "params": {k: v for k, v in params.items() if k != "session_url"}})
        return JSONResponse({"ok": True, "episode": episode.episode})

    async def finish(self, request: Request) -> Response:
        if not self._admin_ok(request):
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        episode = self.episodes.pop(request.path_params["episode"], None)
        if episode is None:
            return JSONResponse({"error": "unknown episode"}, status_code=404)
        summary = episode.summary()
        self._log(episode, {"event": "finish", "summary": summary})
        episode.log.close()
        return JSONResponse(summary)

    async def status(self, request: Request) -> Response:
        if not self._admin_ok(request):
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        episode = self.episodes.get(request.path_params["episode"])
        if episode is None:
            return JSONResponse({"error": "unknown episode"}, status_code=404)
        return JSONResponse(episode.summary())

    async def healthz(self, request: Request) -> Response:
        return JSONResponse({"ok": True, "episodes": len(self.episodes)})

    # ---------- episode traffic ----------
    def _auth(self, request: Request) -> Episode | None:
        episode = self.episodes.get(request.path_params["episode"])
        if episode is None:
            return None
        supplied = request.headers.get("x-api-key") or \
            request.headers.get("authorization", "").removeprefix("Bearer ").strip()
        if not supplied or not hmac.compare_digest(sha256(supplied), episode.token_sha256):
            return None
        return episode

    async def count_tokens(self, request: Request) -> Response:
        episode = self._auth(request)
        if episode is None:
            return _anthropic_error(401, "authentication_error", "invalid episode token")
        body = await request.json()
        normalized, _ = normalize_request(body)
        return JSONResponse({"input_tokens": self.counter.count(request_text(normalized))})

    async def messages(self, request: Request) -> Response:
        episode = self._auth(request)
        if episode is None:
            return _anthropic_error(401, "authentication_error", "invalid episode token")
        raw = await request.body()
        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            return _anthropic_error(400, "invalid_request_error", "invalid JSON")
        stream = bool(body.get("stream"))
        if body.get("model") != episode.model:
            episode.stub_calls += 1
            self._log(episode, {"event": "stub", "model": body.get("model"), "request_sha": sha256(raw.decode())})
            return _synthetic(body.get("model") or "bg-stub", "", stream, recorded=False)
        async with episode.lock:
            return await self._model_call(episode, body, raw, stream)

    async def _model_call(self, episode: Episode, body: dict, raw: bytes, stream: bool) -> Response:
        if episode.stop_reason:
            return self._stop(episode, episode.stop_reason, body, stream)
        elapsed = time.time() - episode.created
        if episode.final_at is not None:
            if episode.final_round_over():
                return self._stop(episode, "final_round_done", body, stream)
        elif episode.final_enabled() and elapsed > episode.wall_s - episode.final_s:
            self._start_final(episode, "wall_clock")
        elif elapsed > episode.wall_s:
            return self._stop(episode, "wall_clock", body, stream)
        elif episode.calls_exhausted():
            if not episode.final_enabled():
                return self._stop(episode, "max_calls", body, stream)
            self._start_final(episode, "max_calls")
        try:
            normalized, norm_stats = normalize_request(body)
        except RequestRejected as exc:
            episode.rejected += 1
            self._log(episode, {"event": "rejected", "reason": str(exc)})
            return _anthropic_error(400, "invalid_request_error", str(exc))
        client_messages = normalized.get("messages", [])
        messages_sha = sha256(json.dumps(client_messages[:1], sort_keys=True))
        if episode.first_messages_sha != messages_sha:
            episode.roots += 1
            episode.first_messages_sha = messages_sha
        requested = int(normalized.get("max_tokens") or episode.max_out)
        if _is_compaction(client_messages):
            return await self._compaction_call(episode, normalized, requested, norm_stats, body, stream)
        if episode.compactions and episode.compactions[-1].get("after_input_est") is None \
                and _is_continued(client_messages):
            pending = episode.compactions[-1]
            pending["after_input_est"] = self._input_estimate(episode, normalized)
            pending["after_call"] = episode.calls + 1
            self._log(episode, {"event": "compaction_resumed", **pending})
        _remember_progress(episode, client_messages)
        previous: tuple[httpx.Response, dict] | None = None
        # In-place continuation: the messages of the cut call, its note and its reasoning.
        prefill: dict | None = None
        while True:
            if prefill is None:
                normalized["messages"], note = self._apply_notes(episode, client_messages)
                input_est = self._input_estimate(episode, normalized)
            else:
                # Exactly the cut call's messages (its notes are not recomputed) plus the cut reply as prefill: the
                # prompt is the cut call's prompt and completion, so its usage is exact.
                normalized["messages"] = [*prefill["messages"], {
                    "role": "assistant", "content": [{"type": "thinking", "thinking": prefill["thinking"]}]}]
                note = prefill["note"]
                input_est = episode.last_input_tokens + episode.last_output_tokens
            window = episode.context
            if (episode.final_enabled() and episode.final_at is None and previous is None
                    and input_est > window - episode.stop_margin - episode.final_reserve):
                self._start_final(episode, "context")
                normalized["messages"], note = self._apply_notes(episode, client_messages)
                input_est = self._input_estimate(episode, normalized)
            if input_est > window - episode.stop_margin:
                if previous is not None:
                    return self._reply(previous[0], stream)
                return self._stop(episode, "context_limit", body, stream, input_est=input_est)
            full = max(1, min(requested, episode.max_out, window - input_est - 256))
            if episode.final_at is not None:
                if episode.final_output_tokens >= episode.final_out:
                    if previous is not None:
                        return self._reply(previous[0], stream)
                    return self._stop(episode, "final_round_done", body, stream)
                full = max(1, min(full, episode.final_out - episode.final_output_tokens))
            capped = previous is None or previous[1]["cut_in_reasoning"] or previous[1].get("nudged", False)
            limit = min(full, episode.reasoning_cap) if (episode.reasoning_cap and capped) else full
            if prefill is not None and episode.cap_continue_out > 0:
                limit = min(full, episode.cap_continue_out)
            normalized["max_tokens"] = limit
            sent = await self._forward(episode, normalized, input_est, note, continuation=previous is not None,
                                       norm_stats=norm_stats)
            if isinstance(sent, Response):
                return self._reply(previous[0], stream) if previous is not None else sent
            upstream, reply = sent
            if prefill is not None:
                # The client replays the continued turn in place of the prefill, so the next request still extends
                # this one for _input_estimate.
                episode.last_message_count -= 1
                episode.last_messages_sha = _messages_sha(prefill["messages"])
                prefill = None
            if reply["stop_reason"] == "max_tokens" and limit >= episode.max_out:
                episode.cap_hits += 1
            cut = reply["stop_reason"] == "max_tokens" and (reply["cut_in_reasoning"] or limit < full)
            if not cut:
                if self._may_nudge(episode, client_messages, reply):
                    self._nudge(episode, client_messages, reply)
                    previous = (upstream, reply)
                    continue
                return self._reply(upstream, stream)
            may_continue = self._may_continue(episode, client_messages)
            if (episode.cap_continue == "inplace" and may_continue and reply["cut_in_reasoning"]
                    and reply["thinking"]):
                self._count_round(episode, client_messages, reply, limit, mode="inplace")
                episode.continuations += 1
                episode.inplace_continuations += 1
                prefill = {"messages": normalized["messages"], "note": note, "thinking": reply["thinking"]}
                previous = (upstream, reply)
                continue
            self._carry(episode, client_messages, reply, limit)
            if not may_continue:
                return self._reply(upstream, stream)
            episode.continuations += 1
            previous = (upstream, reply)

    async def _compaction_call(self, episode: Episode, normalized: dict, requested: int, norm_stats: dict,
                               body: dict, stream: bool) -> Response:
        """Claude Code's auto-compact summary request: the same model and session, counted like any call, but
        without harness notes, the reasoning cap, continuations or nudges (its reply is a summary, not a turn)."""
        input_est = self._input_estimate(episode, normalized)
        if input_est > episode.context - episode.stop_margin:
            return self._stop(episode, "context_limit", body, stream, input_est=input_est)
        normalized["max_tokens"] = max(1, min(requested, episode.max_out, episode.context - input_est - 256))
        before = episode.last_input_tokens + episode.last_output_tokens
        sent = await self._forward(episode, normalized, input_est, None, continuation=False, norm_stats=norm_stats)
        if isinstance(sent, Response):
            return sent
        upstream, reply = sent
        record = {"index": len(episode.compactions) + 1, "t": round(time.time(), 3),
                  "elapsed_s": round(time.time() - episode.created, 1), "call": episode.calls,
                  "context_before": before, "compact_input_tokens": episode.last_input_tokens,
                  "summary_output_tokens": episode.last_output_tokens, "stop_reason": reply["stop_reason"],
                  "after_input_est": None}
        episode.compactions.append(record)
        self._log(episode, {"event": "compaction", **record})
        return self._reply(upstream, stream)

    def _may_continue(self, episode: Episode, client_messages: list) -> bool:
        key = _turn_key(client_messages)
        in_time = (not episode.final_round_over() if episode.final_at is not None
                   else time.time() - episode.created < episode.wall_s)
        return (key is not None and episode.carry.get(key, {}).get("rounds", 0) < episode.continue_max
                and not episode.calls_exhausted() and in_time)

    def _may_nudge(self, episode: Episode, client_messages: list, reply: dict) -> bool:
        """An end_turn with no tool call while nothing under solution/ was written: the episode would end and be
        graded on the unchanged baseline, or on the stub of a from-scratch workspace. For workspaces that start
        implemented, and for from-scratch ones only when the episode was registered with implemented=false
        (the HIP default leaves from-scratch episodes without the nudge)."""
        return ((episode.starts_implemented() or episode.implemented is False) and episode.final_at is None
                and reply["stop_reason"] == "end_turn" and not reply.get("tool_use")
                and episode.nudges < episode.continue_max and _turn_key(client_messages) is not None
                and not episode.edited and not _edited(client_messages) and not episode.calls_exhausted()
                and time.time() - episode.created < episode.wall_s)

    def _nudge(self, episode: Episode, client_messages: list, reply: dict) -> None:
        key = _turn_key(client_messages)
        entry = episode.carry.setdefault(key, {"rounds": 0, "reasoning": []})
        entry.setdefault("nudge", []).append(reply.get("text") or "")
        reply["nudged"] = True
        episode.nudges += 1
        self._log(episode, {"event": "nudge", "call": episode.calls, "position": key[0], "round": episode.nudges,
                            "reply_chars": len(reply.get("text") or "")})

    def _carry(self, episode: Episode, client_messages: list, reply: dict, limit: int) -> None:
        key = _turn_key(client_messages)
        if key is None:
            return
        entry = episode.carry.setdefault(key, {"rounds": 0, "reasoning": []})
        if reply["thinking"]:
            entry["reasoning"].append(reply["thinking"])
        entry["limit"] = limit
        entry["acting"] = not reply["cut_in_reasoning"]
        self._count_round(episode, client_messages, reply, limit, mode="note")

    def _count_round(self, episode: Episode, client_messages: list, reply: dict, limit: int, mode: str) -> None:
        """One more gateway retry of this turn (``continue_max`` counts both modes). An in-place round carries no
        reasoning, so it adds no note to the last user turn."""
        key = _turn_key(client_messages)
        entry = episode.carry.setdefault(key, {"rounds": 0, "reasoning": []})
        entry["rounds"] += 1
        self._log(episode, {"event": "continue", "mode": mode, "call": episode.calls, "position": key[0],
                            "round": entry["rounds"], "limit": limit, "cut_in_reasoning": reply["cut_in_reasoning"],
                            "carried_chars": sum(len(r) for r in entry["reasoning"])})

    def _apply_notes(self, episode: Episode, client_messages: list) -> tuple[list, str | None]:
        """The client's history with every recorded harness note re-applied, plus a fresh note on the last user
        turn (recorded for later requests). Only the last user turn's note is recomputed."""
        out = list(client_messages)
        last = _turn_index(client_messages)
        for index, message in enumerate(out):
            if message.get("role") != "user" or index == last:
                continue
            recorded = episode.notes.get((index, _messages_sha(client_messages[:index])))
            if recorded and recorded["orig"] == _messages_sha([message]):
                out[index] = _append_note(message, recorded["text"])
        if last is None:
            return out, None
        key = (last, _messages_sha(client_messages[:last]))
        parts = []
        if episode.final_at is not None:
            if episode.final_key is None:
                episode.final_key = key
            parts.append(_final_text(episode, first=key == episode.final_key))
        elif episode.reminders and last > 0:
            parts.append(self._reminder(episode, client_messages))
        carried = episode.carry.get(key)
        if carried and carried["reasoning"]:
            parts.append(_carry_text(carried))
        if carried and carried.get("nudge"):
            parts.append(_nudge_text(carried["nudge"], episode.starts_implemented(), episode.seed_mode,
                                     episode.seed_kind))
        if not parts:
            episode.notes.pop(key, None)
            return out, None
        text = "\n\n".join(parts)
        episode.notes[key] = {"orig": _messages_sha([client_messages[last]]), "text": text}
        out[last] = _append_note(client_messages[last], text)
        return out, text

    def _reminder(self, episode: Episode, client_messages: list) -> str:
        elapsed = time.time() - episode.created
        progress = {k: v or episode.progress.get(k, False) for k, v in _progress(client_messages).items()}
        text = f"[harness] {int(elapsed // 60)}m{int(elapsed % 60):02d}s of {episode.wall_s / 60:g}m used"
        late = elapsed > 0.25 * episode.wall_s
        if episode.max_calls >= 0:
            left = max(0, episode.max_calls - episode.calls)
            text += f"; {left} of {episode.max_calls} model calls left."
            late = late or left < 0.75 * episode.max_calls
        elif episode.compact_at:
            used = episode.last_input_tokens + episode.last_output_tokens
            text += (f"; context {used // 1000}K tokens, summarized automatically at about "
                     f"{episode.compact_at // 1000}K.")
        else:
            used = episode.last_input_tokens + episode.last_output_tokens
            text += f"; context {used // 1000}K of {episode.context // 1000}K tokens used."
        if not progress["kernel"] and not episode.starts_implemented():
            text += f" {KERNEL_FILE} has not been written yet."
            if late:
                text += (f" Write a simple correct kernel to {KERNEL_FILE} now and run `aka-eval compile`;"
                         " optimize only after `aka-eval correctness` passes.")
        elif not progress["compile"]:
            text += " The kernel has not been compiled yet: run `aka-eval compile`."
        elif not progress["correctness"]:
            text += " No correctness check has been run yet: run `aka-eval correctness`."
        return text

    async def _forward(self, episode: Episode, normalized: dict, input_est: int, note: str | None,
                       continuation: bool, norm_stats: dict) -> tuple[httpx.Response, dict] | Response:
        episode.calls += 1
        call_index = episode.calls
        log_request = normalized if (self.args.log_full or call_index == 1) else {
            **{k: v for k, v in normalized.items() if k != "messages"},
            "messages_delta": normalized.get("messages", [])[episode.last_message_count:],
            "messages_total": len(normalized.get("messages", [])),
            "messages_sha256": sha256(json.dumps(normalized.get("messages", []), sort_keys=True)),
        }
        if call_index > 1 and not self.args.log_full:
            log_request.pop("system", None)
            log_request.pop("tools", None)
        self._log(episode, {"event": "request", "call": call_index, "normalize": norm_stats,
                            "input_est": input_est, "max_tokens": normalized["max_tokens"],
                            "continuation": continuation, "note": note, "request": log_request})
        started = time.time()
        try:
            upstream = await self.client.post(
                f"{episode.session_url.rstrip('/')}/v1/messages",
                content=json.dumps(normalized).encode(),
                headers={"content-type": "application/json"},
            )
        except httpx.HTTPError as exc:
            episode.upstream_errors["transport"] = episode.upstream_errors.get("transport", 0) + 1
            self._log(episode, {"event": "upstream_error", "call": call_index, "error": repr(exc)})
            episode.calls -= 1
            return _anthropic_error(529, "overloaded_error", "upstream unavailable")
        elapsed = time.time() - started
        content = upstream.content
        if upstream.status_code != 200:
            key = str(upstream.status_code)
            episode.upstream_errors[key] = episode.upstream_errors.get(key, 0) + 1
            if upstream.status_code >= 500 or upstream.status_code == 429:
                episode.calls -= 1
            self._log(episode, {"event": "upstream_status", "call": call_index, "status": upstream.status_code,
                                "body": content[:4000].decode(errors="replace")})
            return Response(content=content, status_code=upstream.status_code,
                            media_type=upstream.headers.get("content-type", "application/json"))
        reply = _response_message(content, upstream.headers.get("content-type", ""))
        summary = _response_summary(content, upstream.headers.get("content-type", ""))
        summary["cut_in_reasoning"] = reply["cut_in_reasoning"]
        if _degenerate((reply.get("thinking") or "") + (reply.get("text") or "")):
            episode.degenerate += 1
            summary["degenerate"] = True
        episode.last_input_tokens = summary.get("input_tokens") or input_est
        episode.last_output_tokens = summary.get("output_tokens") or 0
        episode.last_message_count = len(normalized.get("messages", []))
        episode.last_messages_sha = _messages_sha(normalized.get("messages", []))
        episode.last_prompt_tokens_est = input_est
        episode.max_input_tokens = max(episode.max_input_tokens, episode.last_input_tokens)
        episode.output_tokens += episode.last_output_tokens
        if episode.final_at is not None:
            episode.final_output_tokens += episode.last_output_tokens
        episode.model_s += elapsed
        episode.tool_uses += summary.get("tool_uses", 0)
        reason = summary.get("stop_reason") or "unknown"
        episode.stop_reasons[reason] = episode.stop_reasons.get(reason, 0) + 1
        self._log(episode, {"event": "response", "call": call_index, "elapsed_s": round(elapsed, 3),
                            "summary": summary, "body": content.decode(errors="replace")})
        return upstream, reply

    @staticmethod
    def _reply(upstream: httpx.Response, stream: bool) -> Response:
        media_type = "text/event-stream" if stream else "application/json"
        if not stream and upstream.headers.get("content-type", "").startswith("text/event-stream"):
            media_type = "text/event-stream"
        return Response(content=upstream.content, status_code=200, media_type=media_type,
                        headers={"cache-control": "no-cache"} if stream else None)

    def _input_estimate(self, episode: Episode, normalized: dict) -> int:
        messages = normalized.get("messages", [])
        count = episode.last_message_count
        extends_previous = (episode.calls and count and len(messages) > count
                            and _messages_sha(messages[:count]) == episode.last_messages_sha)
        if extends_previous:
            # Previous prompt + its completion are exact (usage); only the appended turns are estimated.
            delta = messages[count:]
            if delta[0].get("role") == "assistant":
                delta = delta[1:]
            delta_text = "\n".join(_message_text(m) for m in delta)
            known = episode.last_input_tokens + episode.last_output_tokens
            return known + self.counter.count(delta_text) + 16 * len(delta)
        return self.counter.count(request_text(normalized))

    def _start_final(self, episode: Episode, trigger: str) -> None:
        episode.final_at, episode.final_trigger, episode.final_call0 = time.time(), trigger, episode.calls
        self._log(episode, {"event": "final_round", "trigger": trigger, "call": episode.calls,
                            "elapsed_s": round(episode.final_at - episode.created, 1),
                            "context": episode.last_input_tokens + episode.last_output_tokens})

    def _stop(self, episode: Episode, reason: str, body: dict, stream: bool, input_est: int | None = None):
        if episode.stop_reason is None:
            episode.stop_reason = reason
        self._log(episode, {"event": "stop", "reason": reason, "input_est": input_est})
        return _synthetic(body.get("model") or episode.model, "", stream, recorded=False)

    def _log(self, episode: Episode, record: dict) -> None:
        record = {"t": round(time.time(), 3), **record}
        if episode.log is not None:
            episode.log.write(json.dumps(record, ensure_ascii=False) + "\n")


def _messages_sha(messages: list) -> str:
    return sha256(json.dumps(messages, sort_keys=True, separators=(",", ":")))


def _turn_index(client_messages: list) -> int | None:
    """Position of the last user turn, skipping trailing system messages (Claude Code appends environment updates
    and file-change notices as system turns after it); None if the history does not end in a user turn."""
    index = len(client_messages) - 1
    while index >= 0 and client_messages[index].get("role") == "system":
        index -= 1
    if index < 0 or client_messages[index].get("role") != "user":
        return None
    return index


def _turn_key(client_messages: list) -> tuple[int, str] | None:
    """Identifies the last user turn by its position and the client history before it."""
    index = _turn_index(client_messages)
    if index is None:
        return None
    return index, _messages_sha(client_messages[:index])


def _append_note(message: dict, note: str) -> dict:
    """``message`` with ``note`` appended to its last text or tool result, so no new turn is created."""
    content = message.get("content")
    if isinstance(content, str):
        return {**message, "content": f"{content}\n\n{note}"}
    blocks = list(content or [])
    last = blocks[-1] if blocks else None
    if last and last.get("type") == "text":
        blocks[-1] = {**last, "text": f"{last.get('text', '')}\n\n{note}"}
    elif last and last.get("type") == "tool_result":
        inner = last.get("content")
        if inner is None or isinstance(inner, str):
            inner = f"{inner}\n\n{note}" if inner else note
        else:
            inner = [*inner, {"type": "text", "text": note}]
        blocks[-1] = {**last, "content": inner}
    else:
        blocks.append({"type": "text", "text": note})
    return {**message, "content": blocks}


def _carry_text(carried: dict) -> str:
    reasoning = "\n\n".join(carried["reasoning"])
    if carried.get("acting"):
        head = (f"[harness] Your previous reply hit the {carried['limit']}-token output cap for one call and was cut "
                "off before its tool call completed. Your reasoning from that reply is below; do not redo it. Make "
                "the tool call now, keeping it short (write a large file in parts if needed).")
    else:
        head = (f"[harness] Your previous reply hit the {carried['limit']}-token reasoning cap for one call and was "
                "cut off before you acted. Your reasoning so far is below; do not redo it. Finish the thought in a "
                "few sentences and act now: make the next tool call (if no kernel is written yet, write a simple "
                f"correct {KERNEL_FILE} and run `aka-eval compile`).")
    return f"{head}\n<previous_reasoning>\n{reasoning}\n</previous_reasoning>"


SEED_KIND_TEXT = {"compile": "a compile failure", "runtime": "a runtime fault", "numeric": "a numeric mismatch"}


def _nudge_text(replies: list[str], implemented: bool = True, seed_mode: str | None = None,
                seed_kind: str | None = None) -> str:
    previous = (replies[-1] or "(no text)")[-6000:]
    if seed_mode == "optimize":
        head = (f"[harness] You ended your turn, but {SOLUTION_DIR} still holds the starting seed kernel, unchanged. "
                "Your last reply is below; do not repeat it. Keep working: optimize past the seed in "
                f"{SOLUTION_DIR}, running `aka-eval compile`, `aka-eval correctness` and `aka-eval performance` "
                "after each change.")
    elif seed_mode == "repair":
        kind = f" ({SEED_KIND_TEXT[seed_kind]})" if seed_kind in SEED_KIND_TEXT else ""
        head = (f"[harness] You ended your turn, but {SOLUTION_DIR} still holds the broken seed kernel{kind}, "
                "unchanged, so the final grade would score 0. Your last reply is below; do not repeat it. Keep "
                f"working: fix it in {SOLUTION_DIR}, then run `aka-eval compile`, `aka-eval correctness` and "
                "`aka-eval performance`.")
    elif implemented:
        head = (f"[harness] You ended your turn, but {SOLUTION_DIR} is still the unchanged baseline, so the final "
                "grade would score 0 (a score needs a geomean speedup above 1.05x). Your last reply is below; do not "
                f"repeat it. Keep working: implement the optimization in {SOLUTION_DIR}, then run `aka-eval "
                "compile`, `aka-eval correctness` and `aka-eval performance`.")
    else:
        head = (f"[harness] You ended your turn, but {KERNEL_FILE} is still the unimplemented stub, so the final "
                "grade would score 0. Your last reply is below; do not repeat it. Keep working: write a simple, "
                f"correct kernel to {KERNEL_FILE} and run `aka-eval compile` and `aka-eval correctness`, then "
                "optimize it with `aka-eval performance`.")
    return f"{head}\n<previous_reply>\n{previous}\n</previous_reply>"


DEGENERATE_MIN_CHARS = 6000
DEGENERATE_RATIO = 0.08


def _degenerate(text: str) -> bool:
    """A long reply that compresses below DEGENERATE_RATIO is a repetition loop (ordinary prose and code compress to
    about 0.25-0.4)."""
    if len(text) < DEGENERATE_MIN_CHARS:
        return False
    data = text.encode(errors="replace")
    return len(zlib.compress(data, 6)) / len(data) < DEGENERATE_RATIO


def _final_text(episode: "Episode", first: bool) -> str:
    calls_left = max(0, episode.final_calls - (episode.calls - episode.final_call0))
    secs_left = max(0, int(episode.final_s - (time.time() - episode.final_at)))
    limits = (f"{calls_left} model calls, about {max(0, episode.final_out - episode.final_output_tokens) // 1000}K "
              f"output tokens and {secs_left} s")
    if not first:
        return (f"[harness] Final round: {limits} left. Only the kernel in {SOLUTION_DIR} when the episode ends is "
                "graded. End your turn once it is in place.")
    return (f"[harness] Budget reached. Submit your best kernel. Only the kernel in {SOLUTION_DIR} when the episode "
            "ends is graded; earlier versions are not. `aka-eval submit PATH` copies a file (it becomes "
            f"{KERNEL_FILE}) or a directory (it replaces {SOLUTION_DIR}) into place and runs your one remaining "
            f"correctness check on it; `aka-eval submit` alone checks {SOLUTION_DIR} as it is. If you submit nothing, "
            f"{SOLUTION_DIR} as it is now is graded. `aka-eval performance` and `aka-eval run` are no longer "
            f"available. This round has {limits}; then the episode ends. End your turn once the kernel is in place.")


# The graded entry file (solution/kernel.py for FlyDSL); with CC_KERNEL_IMPLEMENTED=1 the workspace starts from a
# copied baseline, so the "not written yet" nudges never apply.
KERNEL_FILE = os.environ.get("CC_KERNEL_FILE", "solution/kernel.hip")
KERNEL_IMPLEMENTED = os.environ.get("CC_KERNEL_IMPLEMENTED", "0") == "1"
KERNEL_WRITE = re.compile(r"(>|tee\s+(-a\s+)?)\s*\S*" + re.escape(KERNEL_FILE))
SOLUTION_DIR = os.path.dirname(KERNEL_FILE) + "/"
_SOL = re.escape(SOLUTION_DIR)
_ARG = r"""["']?[^\s;|&<>"']*"""
# A Bash command that writes under solution/: a redirect, tee, in-place sed/perl, or cp/mv/install/rsync/ln into it,
# rm, patch or git apply/checkout/restore, or Python that writes files. Reading solution/ (cat, python3 solution/x.py
# 2>&1 | tail) is not a write; over-matching only skips a nudge, missing one lets it fire.
SOLUTION_WRITE = re.compile(
    rf"(?:&>|>>?)\|?\s*{_ARG}{_SOL}"
    rf"|\btee\b[^|;&]*{_SOL}"
    rf"|\b(?:sed|perl)\s[^|;&]*-[a-zA-Z]*i[^|;&]*{_SOL}"
    rf"|\b(?:cp|mv|install|rsync|ln)\s[^|;&]*\s{_ARG}{_SOL}[^\s;|&<>\"']*[\"']?\s*(?:$|[;|&)])"
    rf"|\b(?:rm|patch|truncate|touch|mkdir)\s[^|;&]*{_SOL}"
    rf"|\bgit\s+(?:apply|checkout|restore|stash|reset)\b"
    r"|\bopen\([^)]*[\"'][wax]b?\+?[\"']|\bwrite_(?:text|bytes)\(|\bshutil\.(?:copy|move)|\bos\.(?:replace|rename)\(",
    re.MULTILINE)
COMPACTION_PROMPT = "Your task is to create a detailed summary of the conversation so far"
CONTINUED_PREFIX = "This session is being continued from a previous conversation"


def _is_compaction(client_messages: list) -> bool:
    """Claude Code's compaction request: its summary instruction is the last user turn."""
    index = _turn_index(client_messages)
    return index is not None and COMPACTION_PROMPT in _message_text(client_messages[index])


def _is_continued(client_messages: list) -> bool:
    """The first request after a compaction, which starts from the summary."""
    first = next((m for m in client_messages if m.get("role") == "user"), None)
    return first is not None and CONTINUED_PREFIX in _message_text(first)


def _remember_progress(episode: Episode, client_messages: list) -> None:
    episode.edited = episode.edited or _edited(client_messages)
    for key, value in _progress(client_messages).items():
        episode.progress[key] = episode.progress.get(key, False) or value


def _edited(client_messages: list) -> bool:
    """Whether any of the policy's tool calls may have changed a file under solution/."""
    for message in client_messages:
        if message.get("role") != "assistant" or not isinstance(message.get("content"), list):
            continue
        for block in message["content"]:
            if block.get("type") != "tool_use":
                continue
            args = block.get("input") or {}
            if block.get("name") in ("Write", "Edit", "MultiEdit", "NotebookEdit") and \
                    SOLUTION_DIR in str(args.get("file_path") or args.get("notebook_path") or ""):
                return True
            command = str(args.get("command", "")) if block.get("name") == "Bash" else ""
            if SOLUTION_DIR in command and SOLUTION_WRITE.search(command):
                return True
    return False


def _progress(client_messages: list) -> dict:
    """Whether the policy has written the kernel file, compiled and checked it, from its own tool calls."""
    seen = {"kernel": False, "compile": False, "correctness": False}
    for message in client_messages:
        if message.get("role") != "assistant" or not isinstance(message.get("content"), list):
            continue
        for block in message["content"]:
            if block.get("type") != "tool_use":
                continue
            args = block.get("input") or {}
            if block.get("name") in ("Write", "Edit", "MultiEdit") and \
                    str(args.get("file_path", "")).endswith(KERNEL_FILE):
                seen["kernel"] = True
            command = str(args.get("command", "")) if block.get("name") == "Bash" else ""
            if KERNEL_WRITE.search(command):
                seen["kernel"] = True
            if "aka-eval compile" in command:
                seen["compile"] = True
            if "aka-eval correctness" in command:
                seen["correctness"] = True
    return seen


def _response_message(content: bytes, content_type: str) -> dict:
    """Stop reason and reasoning text of a JSON or SSE Messages reply, and whether it was cut off inside its
    reasoning (only thinking blocks, stopped at max_tokens)."""
    kinds: list[str] = []
    thinking: list[str] = []
    texts: list[str] = []
    stop = None
    try:
        if content_type.startswith("text/event-stream") or content.startswith(b"event:"):
            for chunk in content.decode().split("\n\n"):
                data = next((line[5:].strip() for line in chunk.splitlines() if line.startswith("data:")), None)
                if not data:
                    continue
                event = json.loads(data)
                if event.get("type") == "content_block_start":
                    kinds.append(event["content_block"].get("type"))
                    thinking.append(event["content_block"].get("thinking") or "")
                    texts.append(event["content_block"].get("text") or "")
                elif event.get("type") == "content_block_delta" and event["delta"].get("type") == "thinking_delta":
                    thinking[-1] += event["delta"].get("thinking", "")
                elif event.get("type") == "content_block_delta" and event["delta"].get("type") == "text_delta":
                    texts[-1] += event["delta"].get("text", "")
                elif event.get("type") == "message_delta":
                    stop = event.get("delta", {}).get("stop_reason")
        else:
            message = json.loads(content)
            stop = message.get("stop_reason")
            for block in message.get("content", []):
                kinds.append(block.get("type"))
                thinking.append(block.get("thinking") or "")
                texts.append(block.get("text") or "")
    except (ValueError, KeyError, AttributeError, IndexError):
        return {"stop_reason": stop, "thinking": "", "cut_in_reasoning": False, "tool_use": True, "text": ""}
    text = "\n".join(t for k, t in zip(kinds, thinking) if k == "thinking" and t)
    cut = stop == "max_tokens" and bool(kinds) and all(k == "thinking" for k in kinds)
    return {"stop_reason": stop, "thinking": text, "cut_in_reasoning": cut, "tool_use": "tool_use" in kinds,
            "text": "\n".join(t for k, t in zip(kinds, texts) if k == "text" and t)}


def _safe(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name)[:120]


def _anthropic_error(status: int, kind: str, message: str) -> Response:
    return JSONResponse({"type": "error", "error": {"type": kind, "message": message}}, status_code=status)


def _synthetic(model: str, text: str, stream: bool, recorded: bool) -> Response:
    """An end_turn reply that never reaches the session server (so it is never trained on)."""
    message_id = f"msg_cc_gateway_{uuid.uuid4().hex[:20]}"
    usage = {"input_tokens": 0, "output_tokens": 0}
    message = {"id": message_id, "type": "message", "role": "assistant", "model": model,
               "content": [{"type": "text", "text": text}], "stop_reason": "end_turn",
               "stop_sequence": None, "usage": usage}
    headers = {"x-cc-gateway-synthetic": "1"}
    if not stream:
        return JSONResponse(message, headers=headers)
    events = [
        ("message_start", {"type": "message_start", "message": {**message, "content": [], "stop_reason": None}}),
        ("content_block_start", {"type": "content_block_start", "index": 0,
                                 "content_block": {"type": "text", "text": ""}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                 "delta": {"type": "text_delta", "text": text}}),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                           "usage": {"output_tokens": 0}}),
        ("message_stop", {"type": "message_stop"}),
    ]
    payload = "".join(f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in events)
    return Response(content=payload.encode(), media_type="text/event-stream",
                    headers={**headers, "cache-control": "no-cache"})


def _response_summary(content: bytes, content_type: str) -> dict:
    """Usage, stop reason and tool-use count from a JSON or (fake) SSE Messages reply."""
    summary = {"tool_uses": 0}
    try:
        if content_type.startswith("text/event-stream") or content.startswith(b"event:"):
            for chunk in content.decode().split("\n\n"):
                data = next((line[5:].strip() for line in chunk.splitlines() if line.startswith("data:")), None)
                if not data:
                    continue
                event = json.loads(data)
                kind = event.get("type")
                if kind == "message_start":
                    usage = event["message"].get("usage") or {}
                    summary["input_tokens"] = usage.get("input_tokens")
                elif kind == "content_block_start" and event["content_block"].get("type") == "tool_use":
                    summary["tool_uses"] += 1
                elif kind == "message_delta":
                    summary["stop_reason"] = event.get("delta", {}).get("stop_reason")
                    usage = event.get("usage") or {}
                    summary["output_tokens"] = usage.get("output_tokens")
                    if usage.get("input_tokens"):
                        summary["input_tokens"] = usage["input_tokens"]
        else:
            message = json.loads(content)
            usage = message.get("usage") or {}
            summary.update(input_tokens=usage.get("input_tokens"), output_tokens=usage.get("output_tokens"),
                           stop_reason=message.get("stop_reason"),
                           tool_uses=sum(1 for b in message.get("content", []) if b.get("type") == "tool_use"))
    except (ValueError, KeyError, AttributeError) as exc:
        summary["parse_error"] = repr(exc)
    return summary


class DenialLog:
    """ASGI wrapper: every request answered 401/403/404/405 goes to ``<log_dir>/denials.jsonl``.

    Records method, path, status and client address only, never headers or bodies (tokens).
    """

    DENIED = (401, 403, 404, 405)

    def __init__(self, app, path: Path):
        self.app = app
        self.handle = path.open("a", buffering=1)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        status = {}

        async def capture(message):
            if message["type"] == "http.response.start":
                status["code"] = message["status"]
            await send(message)

        await self.app(scope, receive, capture)
        if status.get("code") in self.DENIED:
            client = scope.get("client") or ("", 0)
            self.handle.write(json.dumps({"t": round(time.time(), 3), "event": "gateway_denied",
                                          "method": scope.get("method"), "path": scope.get("path", "")[:200],
                                          "status": status["code"], "client": client[0]}) + "\n")


def build_app(args) -> Starlette:
    gateway = Gateway(args)
    app = Starlette(routes=[
        Route("/healthz", gateway.healthz, methods=["GET"]),
        Route("/episodes", gateway.register, methods=["POST"]),
        Route("/episodes/{episode}", gateway.status, methods=["GET"]),
        Route("/episodes/{episode}", gateway.finish, methods=["DELETE"]),
        Route("/e/{episode}/v1/messages/count_tokens", gateway.count_tokens, methods=["POST"]),
        Route("/e/{episode}/v1/messages", gateway.messages, methods=["POST"]),
    ])
    app.state.gateway = gateway
    app.add_middleware(DenialLog, path=Path(args.log_dir) / "denials.jsonl")
    return app


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=18400)
    parser.add_argument("--served-model", default="glm-5.3-flash")
    parser.add_argument("--admin-token-file", default=os.environ.get("CC_GATEWAY_ADMIN_TOKEN_FILE"))
    parser.add_argument("--tokenizer", default=None, help="HF path for exact prompt counts (else chars/3).")
    parser.add_argument("--log-dir", default="/tmp/cc_gateway_logs")
    parser.add_argument("--log-full", action="store_true", help="Log full requests, not deltas.")
    parser.add_argument("--upstream-read-timeout", type=float, default=1800.0)
    parser.add_argument("--reasoning-cap", type=int, default=int(os.environ.get("CC_REASONING_CAP", "8192")),
                        help="Output cap of a call's first attempt; 0 turns the cap off.")
    parser.add_argument("--continue-max", type=int, default=int(os.environ.get("CC_CONTINUE_MAX", "2")),
                        help="Gateway retries per turn after a reply is cut off; 0 hands every reply to the client.")
    parser.add_argument("--cap-continue-mode", dest="cap_continue", choices=CAP_CONTINUE_MODES,
                        default=os.environ.get("CC_CAP_CONTINUE_MODE", "note"),
                        help="How a reply cut inside its reasoning is continued: note (harness note on the last user "
                             "turn) or inplace (assistant prefill after a closed </think>; needs the session server "
                             "from the same commit).")
    parser.add_argument("--cap-continue-out", dest="cap_continue_out", type=int,
                        default=int(os.environ.get("CC_CAP_CONTINUE_OUT", "0")),
                        help="Output cap of an in-place continuation; 0 uses the reasoning cap.")
    parser.add_argument("--reminders", type=int, choices=(0, 1), default=int(os.environ.get("CC_REMINDERS", "1")))
    return parser.parse_args(argv)


def main():
    import uvicorn

    args = parse_args()
    logging.basicConfig(level=logging.INFO)
    uvicorn.run(build_app(args), host=args.host, port=args.port, log_level="warning", access_log=False)


if __name__ == "__main__":
    main()
