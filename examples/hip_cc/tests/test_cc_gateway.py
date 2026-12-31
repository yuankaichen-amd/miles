"""cc_gateway tests: normalization and replay of 20 captured ``claude -p`` sessions.

The captured logs come from ``capture_cc_sessions.py --phase raw`` (``$P3_RAW_DIR``). The
upstream is the mock session server, which validates every request with Miles' own
Anthropic adapter, so "accepted upstream" here means "accepted by the session server".

    PYTHONPATH=<miles> python3 -m pytest -q examples/hip_cc/tests/test_cc_gateway.py
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import cc_gateway  # noqa: E402
from mock_anthropic import SERVED_MODEL, MockServer, miles_validate  # noqa: E402

RAW_DIR = Path(os.environ.get("P3_RAW_DIR", "/shared_inference/yuankach/glm53/hip-cc/p3/raw"))
ADMIN = "admin-test-token"
UPSTREAM = "http://upstream/sessions/s1"


def captured_logs() -> list[Path]:
    return sorted(RAW_DIR.glob("run*.requests.jsonl"))


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def served_bodies(records: list[dict]) -> list[dict]:
    return [r["body"] for r in records
            if r["path"] == "/v1/messages" and (r.get("body") or {}).get("model") == SERVED_MODEL]


class Harness:
    """Gateway and mock session server in one process, joined by ASGI transports."""

    def __init__(self, tmp_path: Path, **gateway_args):
        admin_file = tmp_path / "admin"
        admin_file.write_text(ADMIN)
        args = SimpleNamespace(admin_token_file=str(admin_file), tokenizer=None, log_dir=str(tmp_path / "logs"),
                               log_full=False, upstream_read_timeout=60.0, served_model=SERVED_MODEL)
        vars(args).update(gateway_args)
        self.mock = MockServer("session", None, thinking=True)
        self.app = cc_gateway.build_app(args)
        self.gateway = self.app.state.gateway
        self.gateway.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=self.mock.app()))
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://gw")
        self.log_dir = Path(args.log_dir)

    async def register(self, episode="ep1", token="tok-1", **params):
        body = {"episode": episode, "token": token, "session_url": UPSTREAM, "model": SERVED_MODEL, **params}
        r = await self.client.post("/episodes", json=body, headers={"authorization": f"Bearer {ADMIN}"})
        assert r.status_code == 200, r.text
        return episode, token

    async def call(self, episode, token, body, path="/v1/messages"):
        return await self.client.post(f"/e/{episode}{path}?beta=true", json=body, headers={"x-api-key": token})

    async def finish(self, episode):
        r = await self.client.delete(f"/episodes/{episode}", headers={"authorization": f"Bearer {ADMIN}"})
        assert r.status_code == 200
        return r.json()


def run(coro):
    return asyncio.run(coro)


def simple_body(text="hi", **extra):
    return {"model": SERVED_MODEL, "max_tokens": 32000, "stream": False,
            "tools": [{"name": "Bash", "description": "run", "input_schema": {"type": "object"}}],
            "messages": [{"role": "user", "content": [{"type": "text", "text": text}]}], **extra}


# ---------------- normalization on the captured traffic ----------------

def test_have_twenty_captured_sessions():
    logs = captured_logs()
    if not logs:
        pytest.skip(f"no captured logs in {RAW_DIR}")
    assert len(logs) == 20
    assert all(served_bodies(load(p)) for p in logs)


@pytest.mark.parametrize("path", captured_logs(), ids=lambda p: p.name.split(".")[0])
def test_normalized_captured_requests_pass_miles_validation(path):
    for body in served_bodies(load(path)):
        normalized, stats = cc_gateway.normalize_request(body)
        assert miles_validate(json.dumps(normalized).encode()) is None
        assert cc_gateway.normalize_request(normalized)[0] == normalized
        wire = json.dumps(normalized)
        assert "cache_control" not in wire and '"is_error"' not in wire
        assert not set(normalized) & set(cc_gateway.DROPPED_TOP_LEVEL)
        assert len(normalized["messages"]) == len(body["messages"])
        uses = [b["id"] for m in normalized["messages"] if isinstance(m["content"], list)
                for b in m["content"] if b.get("type") == "tool_use"]
        results = [b["tool_use_id"] for m in normalized["messages"] if isinstance(m["content"], list)
                   for b in m["content"] if b.get("type") == "tool_result"]
        assert uses == results
        assert all(b.get("type") == "text" for b in normalized.get("system") or [] if isinstance(b, dict))


def test_captured_traffic_needs_normalization():
    """Raw Claude Code requests are what the session server rejects; this is why the gateway exists."""
    logs = captured_logs()
    if not logs:
        pytest.skip("no captured logs")
    bodies = [b for p in logs for b in served_bodies(load(p))]
    rejected = sum(1 for b in bodies if miles_validate(json.dumps(b).encode()))
    print(f"raw served requests {len(bodies)}, rejected by Miles before normalization {rejected}")
    assert rejected > 0


# ---------------- replay ----------------

@pytest.mark.parametrize("path", captured_logs(), ids=lambda p: p.name.split(".")[0])
def test_replay_captured_session(path, tmp_path):
    records = load(path)

    async def go():
        h = Harness(tmp_path)
        episode, token = await h.register(max_out=8192, context=131072, reasoning_cap=0, continue_max=0,
                                          reminders=False)
        served = 0
        for record in records:
            body = record.get("body")
            if record["path"] == "/v1/messages/count_tokens":
                r = await h.call(episode, token, body, "/v1/messages/count_tokens")
                assert r.status_code == 200 and r.json()["input_tokens"] > 0
                continue
            if record["path"] != "/v1/messages":
                continue
            before = len(h.mock.received)
            r = await h.call(episode, token, body)
            assert r.status_code == 200, r.text
            if body.get("model") == SERVED_MODEL:
                served += 1
                assert len(h.mock.received) == before + 1
                sent = h.mock.received[-1]
                assert sent["miles_verdict"] == "ok", sent["miles_verdict"]
                expected, _ = cc_gateway.normalize_request(body)
                assert {k: v for k, v in sent["body"].items() if k != "max_tokens"} == \
                    {k: v for k, v in expected.items() if k != "max_tokens"}
                assert sent["body"]["max_tokens"] <= min(8192, body.get("max_tokens", 8192))
                assert "x-cc-gateway-synthetic" not in r.headers
            else:
                assert len(h.mock.received) == before
                assert r.headers.get("x-cc-gateway-synthetic") == "1"
        summary = await h.finish(episode)
        assert summary["calls"] == served and summary["rejected"] == 0 and not summary["upstream_errors"]
        assert summary["stop_reason"] is None
        events = [json.loads(line)["event"] for line in (h.log_dir / f"{episode}.jsonl").read_text().splitlines()]
        assert events[0] == "register" and events[-1] == "finish"
        assert events.count("request") == served == events.count("response")

    run(go())


@pytest.mark.parametrize("path", captured_logs(), ids=lambda p: p.name.split(".")[0])
def test_replay_with_harness_notes_keeps_history_consistent(path, tmp_path):
    """With reminders on, every request still passes Miles validation, and whenever the client's history
    extends its previous request, what the session server sees extends what it saw before."""
    records = load(path)

    async def go():
        h = Harness(tmp_path)
        episode, token = await h.register(max_out=8192, context=131072)
        previous_client, previous_sent = None, None
        for record in records:
            body = record.get("body")
            if record["path"] != "/v1/messages" or body.get("model") != SERVED_MODEL:
                continue
            r = await h.call(episode, token, body)
            assert r.status_code == 200, r.text
            sent = h.mock.received[-1]
            assert sent["miles_verdict"] == "ok", sent["miles_verdict"]
            client = cc_gateway.normalize_request(body)[0]["messages"]
            sent_messages = sent["body"]["messages"]
            assert len(sent_messages) == len(client)
            turn = cc_gateway._turn_index(client)
            if turn is not None and turn > 0:
                assert "[harness]" in json.dumps(sent_messages[turn])
                assert sent_messages[turn + 1:] == client[turn + 1:]
            else:
                assert sent_messages[-1] == client[-1]
            if previous_client is not None and client[:len(previous_client)] == previous_client:
                assert sent_messages[:len(previous_sent)] == previous_sent
            previous_client, previous_sent = client, sent_messages
        summary = await h.finish(episode)
        assert summary["rejected"] == 0 and not summary["upstream_errors"] and summary["continuations"] == 0

    run(go())


# ---------------- auth ----------------

def test_auth(tmp_path):
    async def go():
        h = Harness(tmp_path)
        episode, token = await h.register()
        assert (await h.call(episode, "wrong", simple_body())).status_code == 401
        assert (await h.call("nope", token, simple_body())).status_code == 401
        assert (await h.client.post(f"/e/{episode}/v1/messages", json=simple_body(),
                                    headers={"authorization": f"Bearer {token}"})).status_code == 200
        assert (await h.client.post("/episodes", json={"episode": "x", "token": "t", "session_url": UPSTREAM},
                                    headers={"authorization": "Bearer wrong"})).status_code == 401
        assert (await h.client.get(f"/episodes/{episode}")).status_code == 401
        assert (await h.client.delete(f"/episodes/{episode}")).status_code == 401
        assert h.gateway.episodes[episode].token_sha256 == cc_gateway.sha256(token)
        log = (h.log_dir / f"{episode}.jsonl").read_text()
        assert token not in log and ADMIN not in log

    run(go())


# ---------------- budgets ----------------

def test_output_clamp(tmp_path):
    async def go():
        h = Harness(tmp_path)
        episode, token = await h.register(max_out=100)
        await h.call(episode, token, simple_body())
        assert h.mock.received[-1]["body"]["max_tokens"] == 100
        episode2, token2 = await h.register("ep2", "tok-2", max_out=16384, context=6000, stop_margin=100)
        body = simple_body("x" * 9000)
        await h.call(episode2, token2, body)
        input_est = h.gateway.counter.count(cc_gateway.request_text(cc_gateway.normalize_request(body)[0]))
        assert h.mock.received[-1]["body"]["max_tokens"] == 6000 - input_est - 256

    run(go())


def test_stop_rule_context_limit(tmp_path):
    async def go():
        h = Harness(tmp_path)
        episode, token = await h.register(context=4000, stop_margin=1000)
        r = await h.call(episode, token, simple_body("y" * 3000))
        assert r.status_code == 200 and len(h.mock.received) == 1
        r = await h.call(episode, token, simple_body("y" * 12000))
        assert r.headers.get("x-cc-gateway-synthetic") == "1" and r.json()["stop_reason"] == "end_turn"
        assert len(h.mock.received) == 1
        r = await h.call(episode, token, simple_body("short"))
        assert r.headers.get("x-cc-gateway-synthetic") == "1" and len(h.mock.received) == 1
        summary = await h.finish(episode)
        assert summary["stop_reason"] == "context_limit" and summary["calls"] == 1

    run(go())


def test_stop_rule_streaming_reply_is_valid_sse(tmp_path):
    async def go():
        h = Harness(tmp_path)
        episode, token = await h.register(context=1000, stop_margin=500)
        r = await h.call(episode, token, simple_body("z" * 6000, stream=True))
        assert r.headers["content-type"].startswith("text/event-stream")
        events = [json.loads(line[5:]) for line in r.text.splitlines() if line.startswith("data:")]
        assert [e["type"] for e in events] == ["message_start", "content_block_start", "content_block_delta",
                                               "content_block_stop", "message_delta", "message_stop"]
        assert events[4]["delta"]["stop_reason"] == "end_turn"

    run(go())


def test_max_calls_and_wall_clock(tmp_path):
    async def go():
        h = Harness(tmp_path)
        episode, token = await h.register(max_calls=2)
        for _ in range(3):
            await h.call(episode, token, simple_body())
        assert len(h.mock.received) == 2
        assert (await h.finish(episode))["stop_reason"] == "max_calls"
        episode, token = await h.register("ep2", "tok-2", wall_s=0)
        r = await h.call(episode, token, simple_body())
        assert r.headers.get("x-cc-gateway-synthetic") == "1" and len(h.mock.received) == 2
        assert (await h.finish(episode))["stop_reason"] == "wall_clock"

    run(go())


def test_negative_max_calls_is_uncapped(tmp_path):
    async def go():
        h = Harness(tmp_path)
        episode, token = await h.register(max_calls=-1)
        for _ in range(5):
            await h.call(episode, token, simple_body())
        assert len(h.mock.received) == 5
        assert (await h.finish(episode))["stop_reason"] is None

    run(go())


def test_input_estimate_uses_previous_usage(tmp_path):
    async def go():
        h = Harness(tmp_path)
        episode, token = await h.register()
        body = simple_body()
        r = await h.call(episode, token, body)
        reply = r.json()
        ep = h.gateway.episodes[episode]
        assert ep.last_input_tokens == reply["usage"]["input_tokens"]
        body2 = {**body, "messages": body["messages"] + [
            {"role": "assistant", "content": reply["content"]},
            {"role": "user", "content": [{"type": "text", "text": "abcdef"}]}]}
        assert h.gateway._input_estimate(ep, cc_gateway.normalize_request(body2)[0]) > \
            reply["usage"]["input_tokens"] + reply["usage"]["output_tokens"]

    run(go())


# ---------------- upstream failures ----------------

def test_upstream_failures(tmp_path):
    async def go():
        h = Harness(tmp_path)
        episode, token = await h.register()
        h.mock.fail_next = [500, 429, 400]
        assert (await h.call(episode, token, simple_body())).status_code == 500
        assert (await h.call(episode, token, simple_body())).status_code == 429
        assert (await h.call(episode, token, simple_body())).status_code == 400
        ep = h.gateway.episodes[episode]
        assert ep.calls == 1 and ep.upstream_errors == {"500": 1, "429": 1, "400": 1}

        async def boom(*a, **k):
            raise httpx.ConnectError("down")
        h.gateway.client.post = boom
        r = await h.call(episode, token, simple_body())
        assert r.status_code == 529 and r.json()["error"]["type"] == "overloaded_error"
        assert ep.calls == 1 and ep.upstream_errors["transport"] == 1

    run(go())


# ---------------- normalization cases Claude Code can produce ----------------

def test_normalize_cases():
    body = {
        "model": SERVED_MODEL, "max_tokens": 10, "thinking": {"type": "enabled", "budget_tokens": 1024},
        "metadata": {"user_id": "u"}, "context_management": {"edits": []}, "output_config": {"effort": "high"},
        "system": [{"type": "text", "text": "sys", "cache_control": {"type": "ephemeral"}}],
        "tools": [{"name": "Bash", "input_schema": {"type": "object"}, "cache_control": {"type": "ephemeral"}},
                  {"type": "web_search_20250305", "name": "web_search"}],
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "q", "cache_control": {"type": "ephemeral"}}]},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "t", "signature": "s"},
                {"type": "redacted_thinking", "data": "xx"},
                {"type": "tool_use", "id": "toolu_1", "name": "Bash", "input": {}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_1", "is_error": True, "content": "boom"}]},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_2", "name": "Read", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_2", "content": [
                {"type": "text", "text": "png"},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA=="}}]}]},
        ],
    }
    out, stats = cc_gateway.normalize_request(body)
    assert miles_validate(json.dumps(out).encode()) is None
    assert [t["name"] for t in out["tools"]] == ["Bash"]
    assert out["messages"][1]["content"][0] == {"type": "thinking", "thinking": "t"}
    assert len(out["messages"][1]["content"]) == 2
    assert out["messages"][2]["content"][0]["content"] == "Error: boom"
    assert out["messages"][4]["content"][0]["content"][1]["type"] == "text"
    assert stats["is_error_results"] == 1 and stats["dropped_blocks"] == 1 and stats["replaced_blocks"] == 1
    assert sorted(stats["dropped_fields"]) == ["context_management", "metadata", "output_config", "thinking"]

    with pytest.raises(cc_gateway.RequestRejected):
        cc_gateway.normalize_request({"model": SERVED_MODEL, "messages": [{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA=="}}]}]})


def test_image_request_is_rejected_not_forwarded(tmp_path):
    async def go():
        h = Harness(tmp_path)
        episode, token = await h.register()
        body = simple_body()
        body["messages"][0]["content"].append(
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA=="}})
        r = await h.call(episode, token, body)
        assert r.status_code == 400 and not h.mock.received
        assert (await h.finish(episode))["rejected"] == 1

    run(go())


def test_logs_are_deltas_after_first_call(tmp_path):
    async def go():
        h = Harness(tmp_path)
        episode, token = await h.register()
        body = simple_body(system="be brief")
        reply = (await h.call(episode, token, body)).json()
        body2 = {**body, "messages": body["messages"] + [
            {"role": "assistant", "content": reply["content"]}, {"role": "user", "content": "next"}]}
        await h.call(episode, token, body2)
        await h.finish(episode)
        reqs = [json.loads(l) for l in (h.log_dir / f"{episode}.jsonl").read_text().splitlines()]
        reqs = [r for r in reqs if r["event"] == "request"]
        assert "system" in reqs[0]["request"] and "messages" in reqs[0]["request"]
        assert "system" not in reqs[1]["request"] and len(reqs[1]["request"]["messages_delta"]) == 2
        assert reqs[1]["request"]["messages_total"] == 3

    run(go())


def test_requests_off_the_allowlist_are_logged(tmp_path):
    h = Harness(tmp_path)

    async def main():
        episode, token = await h.register()
        statuses = [
            (await h.client.get("/sessions/s1/samples")).status_code,
            (await h.client.post("/flush_cache")).status_code,
            (await h.client.post("/episodes", json={}, headers={"authorization": "Bearer wrong"})).status_code,
            (await h.client.get(f"/episodes/{episode}")).status_code,
            (await h.client.post(f"/e/{episode}/v1/messages", json={}, headers={"x-api-key": "wrong"})).status_code,
            (await h.client.get(f"/e/{episode}/v1/messages", headers={"x-api-key": token})).status_code,
        ]
        await h.finish(episode)
        return statuses, token

    statuses, token = run(main())
    assert statuses == [404, 404, 401, 401, 401, 405], statuses
    text = (h.log_dir / "denials.jsonl").read_text()
    records = [json.loads(line) for line in text.splitlines()]
    assert [(r["method"], r["path"], r["status"]) for r in records] == [
        ("GET", "/sessions/s1/samples", 404), ("POST", "/flush_cache", 404), ("POST", "/episodes", 401),
        ("GET", "/episodes/ep1", 401), ("POST", "/e/ep1/v1/messages", 401), ("GET", "/e/ep1/v1/messages", 405)]
    assert token not in text and ADMIN not in text and "wrong" not in text


# ---------------- reasoning cap, continuation of cut-off replies, harness notes ----------------

NUDGE = ("Output token limit hit. Resume directly \u2014 no apology, no recap of what you were doing. Pick up "
         "mid-thought if that is where the cut happened. Break remaining work into smaller pieces.")


def thinking(text):
    return {"type": "thinking", "thinking": text, "signature": "sig"}


def tool(name, args):
    return {"type": "tool_use", "id": f"toolu_{abs(hash((name, json.dumps(args)))) % 10**12:012d}",
            "name": name, "input": args}


def result_for(block, text="ok"):
    return {"role": "user", "content": [{"type": "tool_result", "tool_use_id": block["id"], "content": text}]}


def events_of(h, episode):
    return [json.loads(line) for line in (h.log_dir / f"{episode}.jsonl").read_text().splitlines()]


def test_cut_reasoning_is_carried_into_a_gateway_retry(tmp_path):
    async def go():
        h = Harness(tmp_path)
        episode, token = await h.register(max_out=1000, reasoning_cap=100, reminders=False)
        write = tool("Write", {"file_path": "/workspace/solution/kernel.hip", "content": "k"})
        h.mock.replies = [([thinking("R1 tiling plan")], "max_tokens"), ([thinking("short"), write], "tool_use")]
        body = simple_body("task")
        reply = (await h.call(episode, token, body)).json()
        assert reply["stop_reason"] == "tool_use" and reply["content"][1]["id"] == write["id"]
        first, second = (r["body"] for r in h.mock.received)
        assert first["max_tokens"] == second["max_tokens"] == 100
        assert first["messages"] == body["messages"]
        note = second["messages"][-1]["content"][-1]["text"]
        assert note.startswith("task\n\n[harness] Your previous reply hit the 100-token reasoning cap")
        assert note.endswith("<previous_reasoning>\nR1 tiling plan\n</previous_reasoning>")
        assert all(r["miles_verdict"] == "ok" for r in h.mock.received)

        body2 = {**body, "messages": body["messages"] + [{"role": "assistant", "content": reply["content"]},
                                                         result_for(write)]}
        await h.call(episode, token, body2)
        third = h.mock.received[-1]["body"]["messages"]
        assert third[0] == second["messages"][0]
        assert third[2] == body2["messages"][2]
        summary = await h.finish(episode)
        assert summary["calls"] == 3 and summary["continuations"] == 1
        (cont,) = [e for e in events_of(h, episode) if e["event"] == "continue"]
        assert cont["round"] == 1 and cont["cut_in_reasoning"] and cont["limit"] == 100

    run(go())


ENV_UPDATE = {"role": "system", "content": "# Environment update\n - Primary working directory: /workspace"}


def test_turn_index_skips_trailing_system_messages():
    user = {"role": "user", "content": "u"}
    assistant = {"role": "assistant", "content": "a"}
    system = {"role": "system", "content": "s"}
    assert cc_gateway._turn_index([user]) == 0
    assert cc_gateway._turn_index([user, system]) == 0
    assert cc_gateway._turn_index([user, assistant, user, system, system]) == 2
    assert cc_gateway._turn_index([user, assistant]) is None
    assert cc_gateway._turn_index([user, assistant, system]) is None
    assert cc_gateway._turn_index([system]) is None and cc_gateway._turn_index([]) is None


def test_cut_before_a_trailing_system_message_is_retried_on_the_user_turn(tmp_path):
    """Claude Code can end a request with a system message; the note and the retry go on the user turn before it,
    the system message is sent unchanged, and later requests see the same noted turn."""
    async def go():
        h = Harness(tmp_path)
        episode, token = await h.register(max_out=1000, reasoning_cap=100)
        ls = tool("Bash", {"command": "ls"})
        write = tool("Write", {"file_path": "/workspace/solution/kernel.hip", "content": "k"})
        h.mock.replies = [([thinking("plan before env update")], "max_tokens"), ([write], "tool_use")]
        messages = [{"role": "user", "content": [{"type": "text", "text": "task"}]},
                    {"role": "assistant", "content": [ls]}, result_for(ls, "files"), ENV_UPDATE]
        body = simple_body(messages=messages)
        reply = (await h.call(episode, token, body)).json()
        assert reply["stop_reason"] == "tool_use" and reply["content"][0]["id"] == write["id"]
        first, second = (r["body"]["messages"] for r in h.mock.received)
        assert first[3] == second[3] == ENV_UPDATE
        assert "model calls left" in first[2]["content"][0]["content"]
        noted = second[2]["content"][0]["content"]
        assert noted.startswith("files\n\n[harness] ") and "model calls left" in noted
        assert noted.endswith("<previous_reasoning>\nplan before env update\n</previous_reasoning>")
        assert first[:2] == second[:2] == messages[:2]

        body2 = {**body, "messages": messages + [{"role": "assistant", "content": reply["content"]},
                                                 result_for(write)]}
        await h.call(episode, token, body2)
        third = h.mock.received[-1]["body"]["messages"]
        assert third[:4] == second
        assert all(r["miles_verdict"] == "ok" for r in h.mock.received)
        summary = await h.finish(episode)
        assert summary["calls"] == 3 and summary["continuations"] == 1
        (cont,) = [e for e in events_of(h, episode) if e["event"] == "continue"]
        assert cont["position"] == 2

    run(go())


def test_first_request_ending_in_system_is_retried_without_a_reminder(tmp_path):
    """Claude Code's first request is [user, system]: no reminder on the first turn, but a cut is still retried."""
    async def go():
        h = Harness(tmp_path)
        episode, token = await h.register(max_out=1000, reasoning_cap=100)
        h.mock.replies = [([thinking("first plan")], "max_tokens"), ([tool("Bash", {"command": "ls"})], "tool_use")]
        messages = [{"role": "user", "content": "task"}, ENV_UPDATE]
        assert (await h.call(episode, token, simple_body(messages=messages))).json()["stop_reason"] == "tool_use"
        first, second = (r["body"]["messages"] for r in h.mock.received)
        assert first == messages
        assert second[1] == ENV_UPDATE
        assert "model calls left" not in second[0]["content"]
        assert second[0]["content"].startswith("task\n\n[harness] Your previous reply hit the 100-token reasoning cap")
        assert (await h.finish(episode))["continuations"] == 1

    run(go())


PROBE_REPLAY_DIR = Path(os.environ.get("PROBE_REPLAY_DIR",
                                       "/shared_inference/yuankach/glm53/hip-cc/p0a/probe-567011/replay"))


def probe_replays() -> list[Path]:
    return sorted(PROBE_REPLAY_DIR.glob("*.json"))


def probe_requests(data: dict) -> list[tuple[dict, dict]]:
    """The client requests of one probe episode (extract_probe_requests.py), as full Messages bodies."""
    bodies, messages = [], []
    for request in data["requests"]:
        messages = messages[:request["keep"]] + request["delta"]
        body = {"model": data["model"], "max_tokens": 32000, "stream": request["stream"], "messages": messages}
        if data.get("system"):
            body["system"] = data["system"]
        if data.get("tools"):
            body["tools"] = data["tools"]
        bodies.append((request, body))
    return bodies


def test_probe_replays_have_the_trailing_system_requests():
    """Probe 567011: 13 requests end in a system message, the 5 first requests and 8 mid-episode."""
    replays = probe_replays()
    if not replays:
        pytest.skip(f"no probe replays in {PROBE_REPLAY_DIR}")
    requests = [r for p in replays for r, _ in probe_requests(json.loads(p.read_text()))]
    ending = [r for r in requests if r["ends_in_system"]]
    assert len(replays) == 5 and len(requests) == 147
    assert len(ending) == 13 and sum(r["call"] > 1 for r in ending) == 8
    assert not any(r["had_note"] for r in ending)


@pytest.mark.parametrize("path", probe_replays(), ids=lambda p: p.stem)
def test_probe_replay_retries_cuts_on_requests_ending_in_system(path, tmp_path):
    """Replays a probe episode's client requests; every request that ends in a system message gets a cut-off
    reply first. The gateway must note and retry on the user turn before the system message(s), send those
    unchanged, pass Miles validation, and keep later histories extending what it sent before."""
    data = json.loads(path.read_text())

    async def go():
        h = Harness(tmp_path)
        episode, token = await h.register(max_out=16384, context=131072, max_calls=1000, wall_s=10**6)
        previous_client, previous_sent, expected_continuations = None, None, 0
        for request, body in probe_requests(data):
            client = cc_gateway.normalize_request(body)[0]["messages"]
            turn = cc_gateway._turn_index(client)
            before = len(h.mock.received)
            if request["ends_in_system"]:
                assert turn is not None and client[-1]["role"] == "system"
                h.mock.replies = [([thinking(f"cut plan {request['call']}")], "max_tokens"),
                                  ([tool("Bash", {"command": "ls"})], "tool_use")]
            r = await h.call(episode, token, body)
            assert r.status_code == 200, r.text
            assert h.mock.received[-1]["miles_verdict"] == "ok"
            sent = h.mock.received[-1]["body"]["messages"]
            assert len(sent) == len(client)
            if request["ends_in_system"]:
                expected_continuations += 1
                assert len(h.mock.received) == before + 2 and not h.mock.replies
                first = h.mock.received[before]["body"]["messages"]
                assert first[turn + 1:] == sent[turn + 1:] == client[turn + 1:]
                assert f"cut plan {request['call']}\n</previous_reasoning>" in cc_gateway._message_text(sent[turn])
                if turn > 0:
                    assert "model calls left" in cc_gateway._message_text(first[turn])
            else:
                assert len(h.mock.received) == before + 1
            if previous_client is not None and client[:len(previous_client)] == previous_client:
                assert sent[:len(previous_sent)] == previous_sent
            previous_client, previous_sent = client, sent
        summary = await h.finish(episode)
        assert summary["rejected"] == 0 and not summary["upstream_errors"]
        assert summary["continuations"] == expected_continuations > 0

    run(go())


def test_cut_while_acting_under_the_cap_retries_with_full_output(tmp_path):
    async def go():
        h = Harness(tmp_path)
        episode, token = await h.register(max_out=1000, reasoning_cap=100, reminders=False)
        compile_ = tool("Bash", {"command": "aka-eval compile"})
        h.mock.replies = [([thinking("plan"), compile_], "max_tokens"), ([compile_], "tool_use")]
        reply = (await h.call(episode, token, simple_body("task"))).json()
        assert reply["stop_reason"] == "tool_use"
        first, second = (r["body"] for r in h.mock.received)
        assert (first["max_tokens"], second["max_tokens"]) == (100, 1000)
        note = second["messages"][-1]["content"][-1]["text"]
        assert "100-token output cap" in note and "<previous_reasoning>\nplan\n" in note

    run(go())


def test_continuations_are_bounded_and_the_client_retry_keeps_the_carry(tmp_path):
    async def go():
        h = Harness(tmp_path)
        episode, token = await h.register(max_out=500, reasoning_cap=0, continue_max=2, reminders=False)
        bash = tool("Bash", {"command": "ls"})
        h.mock.replies = [([thinking("A")], "max_tokens"), ([thinking("B")], "max_tokens"),
                          ([thinking("C")], "max_tokens"), ([bash], "tool_use")]
        body = simple_body("task")
        reply = (await h.call(episode, token, body)).json()
        assert reply["stop_reason"] == "max_tokens" and reply["content"][0]["thinking"] == "C"
        assert [r["body"]["max_tokens"] for r in h.mock.received] == [500, 500, 500]
        # Claude Code drops the thinking-only reply and appends its nudge to the last user turn.
        retry = {**body, "messages": [{"role": "user", "content": body["messages"][0]["content"] + [
            {"type": "text", "text": NUDGE}]}]}
        reply = (await h.call(episode, token, retry)).json()
        assert reply["stop_reason"] == "tool_use"
        last = h.mock.received[-1]["body"]["messages"][-1]["content"]
        assert last[0] == {"type": "text", "text": "task"} and last[1]["text"].startswith(NUDGE)
        assert "<previous_reasoning>\nA\n\nB\n\nC\n</previous_reasoning>" in last[1]["text"]
        summary = await h.finish(episode)
        assert summary["calls"] == 4 and summary["continuations"] == 2

    run(go())


def test_no_continuation_when_disabled_or_out_of_calls(tmp_path):
    async def go():
        h = Harness(tmp_path)
        episode, token = await h.register(reasoning_cap=0, continue_max=0)
        h.mock.replies = [([thinking("A")], "max_tokens")]
        assert (await h.call(episode, token, simple_body())).json()["stop_reason"] == "max_tokens"
        assert len(h.mock.received) == 1
        episode, token = await h.register("ep2", "tok-2", reasoning_cap=0, max_calls=1)
        h.mock.replies = [([thinking("A")], "max_tokens")]
        assert (await h.call(episode, token, simple_body())).json()["stop_reason"] == "max_tokens"
        assert len(h.mock.received) == 2
        assert (await h.finish(episode))["continuations"] == 0

    run(go())


def test_streaming_cut_reasoning_is_continued(tmp_path):
    async def go():
        h = Harness(tmp_path)
        episode, token = await h.register(max_out=1000, reasoning_cap=100, reminders=False)
        bash = tool("Bash", {"command": "ls"})
        h.mock.replies = [([thinking("streamed plan")], "max_tokens"), ([bash], "tool_use")]
        r = await h.call(episode, token, simple_body("task", stream=True))
        assert r.headers["content-type"].startswith("text/event-stream")
        events = [json.loads(line[5:]) for line in r.text.splitlines() if line.startswith("data:")]
        assert [e["delta"]["stop_reason"] for e in events if e["type"] == "message_delta"] == ["tool_use"]
        last = h.mock.received[-1]["body"]["messages"][-1]
        assert "<previous_reasoning>\nstreamed plan\n" in cc_gateway._message_text(last)

    run(go())


PREFILL_R1 = {"role": "assistant", "content": [{"type": "thinking", "thinking": "R1 tiling plan"}]}


def test_inplace_continuation_resends_the_cut_call_with_a_prefill(tmp_path):
    """cap_continue=inplace: the retry is the cut call's exact messages (reminder note included, not recomputed)
    plus the cut reasoning as an assistant prefill; the client gets the continued turn and replays it, and the next
    request still extends what was sent."""
    async def go():
        h = Harness(tmp_path)
        episode, token = await h.register(max_out=1000, reasoning_cap=100, cap_continue="inplace")
        # Every recomputed reminder differs (like the real one's clock), so an edited earlier turn would show.
        reminders = iter(range(1, 100))
        h.gateway._reminder = lambda episode, messages: f"[harness] reminder {next(reminders)}"
        write = tool("Write", {"file_path": "/workspace/solution/kernel.hip", "content": "k"})
        # The session server answers an in-place continuation with the whole turn: cut reasoning plus continuation.
        h.mock.replies = [([thinking("R1 tiling plan")], "max_tokens"), ([thinking("R1 tiling plan"), write],
                                                                          "tool_use")]
        ls = tool("Bash", {"command": "ls"})
        body = simple_body(messages=[{"role": "user", "content": [{"type": "text", "text": "task"}]},
                                     {"role": "assistant", "content": [ls]}, result_for(ls, "files")])
        reply = (await h.call(episode, token, body)).json()
        assert reply["stop_reason"] == "tool_use" and reply["content"][1]["id"] == write["id"]
        first, second = (r["body"] for r in h.mock.received)
        assert second["messages"] == first["messages"] + [PREFILL_R1]
        assert cc_gateway._message_text(first["messages"][-1]).endswith("[harness] reminder 1")
        assert first["max_tokens"] == second["max_tokens"] == 100
        assert "[harness] Your previous reply" not in json.dumps(second)
        assert all(r["miles_verdict"] == "ok" for r in h.mock.received)

        body2 = {**body, "messages": body["messages"] + [{"role": "assistant", "content": reply["content"]},
                                                         result_for(write)]}
        await h.call(episode, token, body2)
        third = h.mock.received[-1]["body"]["messages"]
        assert third[:3] == first["messages"]
        assert third[3]["content"] == [{k: v for k, v in b.items() if k != "signature"} for b in reply["content"]]
        summary = await h.finish(episode)
        assert summary["calls"] == 3 and summary["continuations"] == summary["inplace_continuations"] == 1
        assert summary["cap_continue"] == "inplace"
        (cont,) = [e for e in events_of(h, episode) if e["event"] == "continue"]
        assert cont["mode"] == "inplace" and cont["round"] == 1 and cont["carried_chars"] == 0
        requests = [e for e in events_of(h, episode) if e["event"] == "request"]
        responses = [e for e in events_of(h, episode) if e["event"] == "response"]
        usage = responses[0]["summary"]
        assert requests[1]["input_est"] == usage["input_tokens"] + usage["output_tokens"]
        # The continued turn replaces the prefill, so the third call's estimate builds on the second call's usage.
        usage = responses[1]["summary"]
        assert requests[2]["input_est"] > usage["input_tokens"] + usage["output_tokens"]
        assert requests[2]["request"]["messages_delta"][0]["role"] == "assistant"

    run(go())


def test_inplace_cut_again_falls_back_to_the_note(tmp_path):
    """A continuation cut while acting cannot be continued in place (its reasoning is closed): the next round is
    the note retry, counted against continue_max; cap_continue_out caps the in-place continuation."""
    async def go():
        h = Harness(tmp_path)
        episode, token = await h.register(max_out=1000, reasoning_cap=100, cap_continue="inplace",
                                          cap_continue_out=50, continue_max=2, reminders=False)
        write = tool("Write", {"file_path": "/workspace/solution/kernel.hip", "content": "k"})
        h.mock.replies = [([thinking("R1")], "max_tokens"), ([thinking("R1"), write], "max_tokens"),
                          ([write], "tool_use")]
        body = simple_body("task")
        reply = (await h.call(episode, token, body)).json()
        assert reply["stop_reason"] == "tool_use"
        first, second, third = (r["body"] for r in h.mock.received)
        assert [first["max_tokens"], second["max_tokens"], third["max_tokens"]] == [100, 50, 1000]
        assert second["messages"] == first["messages"] + [
            {"role": "assistant", "content": [{"type": "thinking", "thinking": "R1"}]}]
        assert len(third["messages"]) == 1
        note = third["messages"][-1]["content"][-1]["text"]
        assert "100-token output cap" not in note and "50-token output cap" in note
        assert note.endswith("<previous_reasoning>\nR1\n</previous_reasoning>")
        summary = await h.finish(episode)
        assert summary["continuations"] == 2 and summary["inplace_continuations"] == 1
        assert [e["mode"] for e in events_of(h, episode) if e["event"] == "continue"] == ["inplace", "note"]

    run(go())


def test_inplace_keeps_continue_max_and_streams(tmp_path):
    async def go():
        h = Harness(tmp_path)
        episode, token = await h.register(reasoning_cap=100, continue_max=0, cap_continue="inplace")
        h.mock.replies = [([thinking("A")], "max_tokens")]
        assert (await h.call(episode, token, simple_body())).json()["stop_reason"] == "max_tokens"
        assert len(h.mock.received) == 1
        episode, token = await h.register("ep2", "tok-2", max_out=1000, reasoning_cap=100, cap_continue="inplace")
        bash = tool("Bash", {"command": "ls"})
        h.mock.replies = [([thinking("streamed plan")], "max_tokens"), ([thinking("streamed plan"), bash],
                                                                         "tool_use")]
        r = await h.call(episode, token, simple_body("task", stream=True))
        events = [json.loads(line[5:]) for line in r.text.splitlines() if line.startswith("data:")]
        assert [e["delta"]["stop_reason"] for e in events if e["type"] == "message_delta"] == ["tool_use"]
        assert h.mock.received[-1]["body"]["messages"][-1] == {
            "role": "assistant", "content": [{"type": "thinking", "thinking": "streamed plan"}]}
        assert (await h.finish(episode))["inplace_continuations"] == 1

    run(go())


def test_cap_continue_mode_flag_env_and_validation(tmp_path, monkeypatch):
    assert cc_gateway.parse_args([]).cap_continue == "note"
    monkeypatch.setenv("CC_CAP_CONTINUE_MODE", "inplace")
    monkeypatch.setenv("CC_CAP_CONTINUE_OUT", "4096")
    args = cc_gateway.parse_args([])
    assert (args.cap_continue, args.cap_continue_out) == ("inplace", 4096)
    assert cc_gateway.parse_args(["--cap-continue-mode", "note"]).cap_continue == "note"

    async def go():
        h = Harness(tmp_path, cap_continue="inplace", cap_continue_out=0)
        await h.register()
        assert (await h.finish("ep1"))["cap_continue"] == "inplace"
        await h.register("ep2", "tok-2", cap_continue="note")
        assert (await h.finish("ep2"))["cap_continue"] == "note"
        r = await h.client.post("/episodes", headers={"authorization": f"Bearer {ADMIN}"}, json={
            "episode": "ep3", "token": "t", "session_url": UPSTREAM, "cap_continue": "bogus"})
        assert r.status_code == 400

    run(go())


def test_reminders_report_time_calls_and_progress(tmp_path):
    async def go():
        h = Harness(tmp_path)
        episode, token = await h.register(reasoning_cap=0, max_calls=40, wall_s=1200)
        body = simple_body("task")
        await h.call(episode, token, body)
        assert h.mock.received[-1]["body"]["messages"] == body["messages"]

        def note_of_last():
            content = h.mock.received[-1]["body"]["messages"][-1]["content"]
            return content[-1]["content"]

        messages = list(body["messages"])
        steps = [
            (tool("Read", {"file_path": "/workspace/README.md"}), "solution/kernel.hip has not been written yet."),
            (tool("Read", {"file_path": "/kb/INDEX.md"}), "Write a simple correct kernel"),
            (tool("Bash", {"command": "cat > solution/kernel.hip <<'EOF'\nx\nEOF"}), "has not been compiled yet"),
            (tool("Bash", {"command": "aka-eval compile"}), "No correctness check has been run yet"),
            (tool("Bash", {"command": "aka-eval correctness"}), None),
        ]
        sent_before = None
        for index, (block, expected) in enumerate(steps):
            if index == 1:
                h.gateway.episodes[episode].created -= 600
            messages += [{"role": "assistant", "content": [block]}, result_for(block, "out")]
            await h.call(episode, token, {**body, "messages": messages})
            sent = h.mock.received[-1]["body"]["messages"]
            note = note_of_last()
            assert note.startswith("out\n\n[harness] ") and f"of 40 model calls left." in note
            assert f"{40 - index - 1} of 40 model calls left." in note
            if expected:
                assert expected in note
            else:
                assert note.endswith("model calls left.")
            if sent_before is not None:
                assert sent[:len(sent_before)] == sent_before
            sent_before = sent
        assert "10m" in note_of_last() and "of 20m used" in note_of_last()

    run(go())


def text_block(text):
    return {"type": "text", "text": text}


@pytest.fixture
def implemented(monkeypatch):
    monkeypatch.setattr(cc_gateway, "KERNEL_IMPLEMENTED", True)
    monkeypatch.setattr(cc_gateway, "SOLUTION_DIR", "solution/")


def test_end_turn_on_an_unchanged_baseline_is_nudged(tmp_path, implemented):
    async def go():
        h = Harness(tmp_path)
        episode, token = await h.register(max_out=1000, reasoning_cap=100, continue_max=2, reminders=False)
        compile_ = tool("Bash", {"command": "aka-eval compile"})
        h.mock.replies = [([text_block("Bottleneck: K/V re-reads.")], "end_turn"), ([compile_], "tool_use")]
        reply = (await h.call(episode, token, simple_body("task"))).json()
        assert reply["stop_reason"] == "tool_use"
        first, second = (r["body"] for r in h.mock.received)
        assert first["max_tokens"] == second["max_tokens"] == 100
        note = second["messages"][-1]["content"][-1]["text"]
        assert "solution/ is still the unchanged baseline" in note
        assert note.endswith("<previous_reply>\nBottleneck: K/V re-reads.\n</previous_reply>")
        summary = await h.finish(episode)
        assert summary["nudges"] == 1 and summary["continuations"] == 0
        (nudge,) = [e for e in events_of(h, episode) if e["event"] == "nudge"]
        assert nudge["round"] == 1

    run(go())


def test_nudges_are_bounded_per_episode(tmp_path, implemented):
    async def go():
        h = Harness(tmp_path)
        episode, token = await h.register(reasoning_cap=0, continue_max=2, reminders=False)
        h.mock.replies = [([text_block(t)], "end_turn") for t in "ABC"]
        reply = (await h.call(episode, token, simple_body("task"))).json()
        assert reply["stop_reason"] == "end_turn" and reply["content"][0]["text"] == "C"
        assert len(h.mock.received) == 3
        h.mock.replies = [([text_block("D")], "end_turn")]
        await h.call(episode, token, simple_body("again"))
        assert len(h.mock.received) == 4 and (await h.finish(episode))["nudges"] == 2

    run(go())


def test_no_nudge_after_an_edit_or_for_unimplemented_workspaces(tmp_path, implemented, monkeypatch):
    async def go():
        h = Harness(tmp_path)
        episode, token = await h.register(reasoning_cap=0, reminders=False)
        edit = tool("Edit", {"file_path": "/workspace/solution/kernel.py", "old_string": "a", "new_string": "b"})
        body = simple_body("task")
        body["messages"] += [{"role": "assistant", "content": [edit]}, result_for(edit)]
        h.mock.replies = [([text_block("done")], "end_turn")]
        assert (await h.call(episode, token, body)).json()["stop_reason"] == "end_turn"
        assert len(h.mock.received) == 1

        monkeypatch.setattr(cc_gateway, "KERNEL_IMPLEMENTED", False)
        episode, token = await h.register("ep2", "tok-2", reasoning_cap=0, reminders=False)
        h.mock.replies = [([text_block("done")], "end_turn")]
        assert (await h.call(episode, token, simple_body("task"))).json()["stop_reason"] == "end_turn"
        assert len(h.mock.received) == 2

    run(go())


def test_from_scratch_episodes_registered_unimplemented_are_nudged_on_the_stub(tmp_path, monkeypatch):
    monkeypatch.setattr(cc_gateway, "KERNEL_IMPLEMENTED", True)
    monkeypatch.setattr(cc_gateway, "SOLUTION_DIR", "solution/")
    monkeypatch.setattr(cc_gateway, "KERNEL_FILE", "solution/kernel.py")

    async def go():
        h = Harness(tmp_path)
        episode, token = await h.register(reasoning_cap=0, continue_max=2, reminders=False, implemented=False)
        compile_ = tool("Bash", {"command": "aka-eval compile"})
        h.mock.replies = [([text_block("Plan: tile 64x64.")], "end_turn"), ([compile_], "tool_use")]
        assert (await h.call(episode, token, simple_body("task"))).json()["stop_reason"] == "tool_use"
        note = h.mock.received[1]["body"]["messages"][-1]["content"][-1]["text"]
        assert "solution/kernel.py is still the unimplemented stub" in note
        assert "unchanged baseline" not in note
        assert (await h.finish(episode))["nudges"] == 1

        episode, token = await h.register("ep2", "tok-2", reasoning_cap=0, reminders=False, implemented=False)
        write = tool("Write", {"file_path": "/workspace/solution/kernel.py", "content": "x"})
        body = simple_body("task")
        body["messages"] += [{"role": "assistant", "content": [write]}, result_for(write)]
        h.mock.replies = [([text_block("done")], "end_turn")]
        assert (await h.call(episode, token, body)).json()["stop_reason"] == "end_turn"
        assert len(h.mock.received) == 3

    run(go())


@pytest.mark.parametrize("mode, kind, expected", [
    ("optimize", "pass", "solution/ still holds the starting seed kernel, unchanged. "),
    ("repair", "compile", "solution/ still holds the broken seed kernel (a compile failure), unchanged, so the final "
                          "grade would score 0."),
    ("repair", "runtime", "solution/ still holds the broken seed kernel (a runtime fault), unchanged"),
    ("repair", "numeric", "solution/ still holds the broken seed kernel (a numeric mismatch), unchanged"),
    ("repair", None, "solution/ still holds the broken seed kernel, unchanged"),
])
def test_seeded_episodes_get_a_nudge_for_their_mode(tmp_path, implemented, mode, kind, expected):
    async def go():
        h = Harness(tmp_path)
        episode, token = await h.register(reasoning_cap=0, continue_max=2, reminders=False, implemented=True,
                                          seed_mode=mode, seed_kind=kind)
        compile_ = tool("Bash", {"command": "aka-eval compile"})
        h.mock.replies = [([text_block("Looks fine.")], "end_turn"), ([compile_], "tool_use")]
        assert (await h.call(episode, token, simple_body("task"))).json()["stop_reason"] == "tool_use"
        note = h.mock.received[1]["body"]["messages"][-1]["content"][-1]["text"]
        assert expected in note
        assert "baseline" not in note and "1.05x" not in note
        assert note.endswith("<previous_reply>\nLooks fine.\n</previous_reply>")
        if mode == "optimize":
            assert "score 0" not in note and "broken" not in note and "optimize past the seed" in note
        else:
            assert "starting seed" not in note and "fix it in solution/" in note
        assert (await h.finish(episode))["nudges"] == 1
        (register,) = [e for e in events_of(h, episode) if e["event"] == "register"]
        assert register["params"]["seed_mode"] == mode

    run(go())


def test_nudge_text_keeps_the_baseline_and_stub_wording():
    baseline = cc_gateway._nudge_text(["r"], True)
    assert "is still the unchanged baseline" in baseline and "above 1.05x" in baseline
    assert cc_gateway._nudge_text(["r"], True, None, "numeric") == baseline
    assert "is still the unimplemented stub" in cc_gateway._nudge_text(["r"], False)


def test_unregistered_from_scratch_episodes_keep_no_nudge(tmp_path, monkeypatch):
    monkeypatch.setattr(cc_gateway, "KERNEL_IMPLEMENTED", False)
    monkeypatch.setattr(cc_gateway, "SOLUTION_DIR", "solution/")

    async def go():
        h = Harness(tmp_path)
        episode, token = await h.register(reasoning_cap=0, reminders=False)
        h.mock.replies = [([text_block("done")], "end_turn")]
        assert (await h.call(episode, token, simple_body("task"))).json()["stop_reason"] == "end_turn"
        assert len(h.mock.received) == 1

        episode, token = await h.register("ep2", "tok-2", reasoning_cap=0, reminders=False, implemented=True)
        h.mock.replies = [([text_block("done")], "end_turn"), ([text_block("still done")], "end_turn"),
                          ([text_block("really")], "end_turn")]
        await h.call(episode, token, simple_body("task"))
        assert (await h.finish(episode))["nudges"] == 2

    run(go())


def test_compaction_call_is_forwarded_counted_and_never_nudged(tmp_path, implemented):
    async def go():
        h = Harness(tmp_path)
        episode, token = await h.register(max_out=16384, reasoning_cap=100, continue_max=2, max_calls=-1,
                                          compact_at=150000)
        edit = tool("Edit", {"file_path": "/workspace/solution/kernel.py", "old_string": "a", "new_string": "b"})
        body = simple_body("task")
        body["messages"] += [{"role": "assistant", "content": [edit]}, result_for(edit)]
        h.mock.replies = [([tool("Bash", {"command": "aka-eval compile"})], "tool_use")]
        await h.call(episode, token, body)
        assert "summarized automatically at about 150K" in h.mock.received[-1]["body"]["messages"][-1][
            "content"][-1]["content"]

        compact = {**body, "messages": body["messages"] + [{"role": "assistant", "content": [text_block("ok")]},
                   {"role": "user", "content": [text_block(cc_gateway.COMPACTION_PROMPT + ", paying attention ...")]}]}
        h.mock.replies = [([text_block("<summary>work so far</summary>")], "end_turn")]
        reply = (await h.call(episode, token, compact)).json()
        assert reply["content"][0]["text"] == "<summary>work so far</summary>"
        sent = h.mock.received[-1]["body"]
        assert sent["max_tokens"] == 16384 and "[harness]" not in json.dumps(sent["messages"][-1])

        # After the summary, the history no longer shows the edit; the episode remembers it, so no nudge.
        resumed = simple_body(cc_gateway.CONTINUED_PREFIX + " that ran out of context. <summary>...</summary>")
        h.mock.replies = [([text_block("All done.")], "end_turn")]
        assert (await h.call(episode, token, resumed)).json()["content"][0]["text"] == "All done."
        summary = await h.finish(episode)
        assert summary["calls"] == 3 and summary["nudges"] == 0 and summary["compactions"] == 1
        (event,) = summary["compaction_events"]
        assert event["call"] == 2 and event["after_call"] == 3 and event["after_input_est"] > 0
        assert event["context_before"] > 0 and event["summary_output_tokens"] > 0
        kinds = [e["event"] for e in events_of(h, episode)]
        assert "compaction" in kinds and "compaction_resumed" in kinds and "nudge" not in kinds

    run(go())


def test_edited_detects_bash_writes_into_solution():
    def calls(command):
        return [{"role": "assistant", "content": [tool("Bash", {"command": command})]}]
    old = cc_gateway.SOLUTION_DIR
    cc_gateway.SOLUTION_DIR = "solution/"
    try:
        assert cc_gateway._edited(calls("cat > solution/kernel.py <<'EOF'\nx\nEOF"))
        assert cc_gateway._edited(calls("sed -i 's/a/b/' solution/kernel.py"))
        assert cc_gateway._edited(calls("python - <<'EOF'\nopen('solution/kernel.py','w').write(s)\nEOF"))
        assert not cc_gateway._edited(calls("cat solution/kernel.py"))
        assert not cc_gateway._edited(calls("aka-eval correctness"))
        for write in ("echo x >> /workspace/solution/kernel.py", "python3 gen.py > solution/kernel.py 2>&1",
                      "tee solution/kernel.py < /tmp/k.py", "cp /tmp/k.py solution/kernel.py",
                      "cp -r scratch/v2/. solution/ && aka-eval compile", "mv solution/kernel.py solution/old.py",
                      "rm solution/helper.py", "patch -p0 solution/kernel.py < fix.diff",
                      "perl -pi -e 's/a/b/' solution/kernel.py", "python3 -c \"import pathlib; "
                      "pathlib.Path('solution/kernel.py').write_text(s)\""):
            assert cc_gateway._edited(calls(write)), write
        for read in ("python3 solution/kernel.py 2>&1 | tail -20", "cat solution/kernel.py > /tmp/k.py",
                     "cp solution/kernel.py /tmp/backup.py", "grep -n BLOCK solution/kernel.py | head",
                     "wc -l solution/*.py && ls solution/ 2>/dev/null", "diff solution/kernel.py /tmp/k.py >/dev/null",
                     "python3 -c \"print(open('solution/kernel.py').read()[:200])\"",
                     "sed -n '1,40p' solution/kernel.py"):
            assert not cc_gateway._edited(calls(read)), read
    finally:
        cc_gateway.SOLUTION_DIR = old


def test_append_note_forms():
    note = "[harness] n"
    assert cc_gateway._append_note({"role": "user", "content": "a"}, note)["content"] == "a\n\n[harness] n"
    text = cc_gateway._append_note({"role": "user", "content": [{"type": "text", "text": "a"}]}, note)
    assert text["content"] == [{"type": "text", "text": "a\n\n[harness] n"}]
    res = {"type": "tool_result", "tool_use_id": "t"}
    assert cc_gateway._append_note({"role": "user", "content": [{**res, "content": "o"}]}, note)["content"][0][
        "content"] == "o\n\n[harness] n"
    assert cc_gateway._append_note({"role": "user", "content": [res]}, note)["content"][0]["content"] == note
    listed = cc_gateway._append_note({"role": "user", "content": [{**res, "content": [{"type": "text", "text": "o"}]}]},
                                     note)
    assert listed["content"][0]["content"] == [{"type": "text", "text": "o"}, {"type": "text", "text": note}]
    original = {"role": "user", "content": [{"type": "text", "text": "a"}]}
    cc_gateway._append_note(original, note)
    assert original == {"role": "user", "content": [{"type": "text", "text": "a"}]}


def test_progress_detection():
    def assistant(*blocks):
        return {"role": "assistant", "content": list(blocks)}

    assert cc_gateway._progress([assistant(tool("Read", {"file_path": "solution/kernel.hip"}))]) == \
        {"kernel": False, "compile": False, "correctness": False}
    assert cc_gateway._progress([assistant(tool("Edit", {"file_path": "/workspace/solution/kernel.hip"}))])["kernel"]
    assert cc_gateway._progress([assistant(tool("Bash", {"command": "tee solution/kernel.hip < x"}))])["kernel"]
    assert not cc_gateway._progress([assistant(tool("Bash", {"command": "cat solution/kernel.hip"}))])["kernel"]
