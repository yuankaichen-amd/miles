"""cc_runner unit tests: eval-proxy budgets, dedupe, retries and unavailable checks, the forwarder
allowlist, the socket-bind guard, resource remarks and stream metrics. No docker, no network.

    PYTHONPATH=<miles> python3 -m pytest -q examples/hip_cc/tests/test_cc_runner.py
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import io
import json
import sys
import tarfile
from importlib.machinery import SourceFileLoader
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent)]

import cc_http  # noqa: E402
import cc_runner  # noqa: E402
import cc_workspace  # noqa: E402
from hip_grader_client import Result, Stats  # noqa: E402

aka_eval = SourceFileLoader("aka_eval", str(HERE.parent / "image" / "aka_eval.py")).load_module()

SECRET = "Zq9-gateway-secret-xK2"
GOOD = "__global__ void k() {}  // good"
WRONG = "__global__ void k() {}  // wrong"


class FakeClient:
    """Scripted grader replies keyed by path; records every payload."""

    def __init__(self, script: dict[str, list[Result]] | None = None, timeout: float = 900.0):
        self.script = script or {}
        self.calls: list[tuple[str, dict]] = []
        self.timeouts: list[float | None] = []
        self.timeout = timeout
        self.stats = Stats()

    def call(self, method, path, payload=None):
        self.calls.append((path, payload))
        queue = self.script.get(path)
        if queue:
            result = queue.pop(0) if len(queue) > 1 else queue[0]
        else:
            correct = "good" in (payload or {}).get("code", "")
            result = Result("ok", 200, {"compiled": True, "correct": correct, "elapsed_s": 1.0})
        self.stats.record(result)
        return result

    def call_with_retry(self, method, path, payload=None, *, retries=1, delay_s=5.0, sleep=None, timeout=None,
                        terminal_timeout=False):
        self.timeouts.append(timeout)
        result = self.call(method, path, payload)
        for _ in range(retries):
            if result.kind != "infra" or (terminal_timeout and result.timed_out):
                break
            result = self.call(method, path, payload)
        return result


class NullLog:
    def __init__(self):
        self.events = []

    def __call__(self, event, **fields):
        self.events.append({"event": event, **fields})


def make_proxy(tmp_path, client, proxy_kwargs=None, **spec_overrides):
    ws = tmp_path / "ws"
    (ws / "solution").mkdir(parents=True, exist_ok=True)
    (ws / "solution" / "kernel.hip").write_text("// stub\n")
    body = {"episode": "ep1", "task_id": "t2h/x/y", "task_version": "v", "workspace_dir": str(ws),
            "gateway_url": "http://127.0.0.1:1", "gateway_token": SECRET, "model": "m", **spec_overrides}
    spec = cc_runner.EpisodeSpec.from_json(body)
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=2)
    return cc_runner.EvalProxy(spec, client, NullLog(), pool, retry_delay_s=0, **(proxy_kwargs or {}))


def run(coro):
    return asyncio.run(coro)


TIMEOUT = Result("infra", 0, None, "transport: TimeoutError", timed_out=True)


def test_correctness_is_charged_once_per_code_and_cached(tmp_path):
    client = FakeClient()
    proxy = make_proxy(tmp_path, client)
    ok, text = run(proxy.check("correctness", GOOD))
    assert ok and "correctness check 1/10" in text
    ok, text = run(proxy.check("correctness", GOOD))
    assert ok and "not charged" in text
    assert proxy.used["correctness"] == 1 and len(client.calls) == 1
    run(proxy.check("correctness", WRONG))
    assert proxy.used["correctness"] == 2
    assert [p["seq"] for _, p in client.calls] == [1, 2]


def test_budget_exhaustion_is_reported_and_not_sent(tmp_path):
    client = FakeClient()
    proxy = make_proxy(tmp_path, client, budgets={"correctness": 2})
    for i in range(2):
        run(proxy.check("correctness", f"{GOOD} {i}"))
    ok, text = run(proxy.check("correctness", f"{GOOD} 3"))
    assert not ok and "budget exhausted" in text
    assert len(client.calls) == 2


def test_infra_retries_once_then_reports_unavailable_uncharged(tmp_path):
    client = FakeClient({"/tool/performance": [Result("infra", 502, {}, "HTTP 502")]})
    proxy = make_proxy(tmp_path, client)
    ok, text = run(proxy.check("performance", GOOD))
    assert not ok and "not counted against your budget" in text
    assert proxy.used["performance"] == 0 and proxy.unavailable["performance"] == 1
    assert len(client.calls) == 2


def test_retry_after_502_succeeds_and_charges_once(tmp_path):
    client = FakeClient({"/tool/correctness": [Result("infra", 502, {}, "HTTP 502"),
                                               Result("ok", 200, {"correct": True})]})
    proxy = make_proxy(tmp_path, client)
    ok, _ = run(proxy.check("correctness", GOOD))
    assert ok and proxy.used["correctness"] == 1
    seqs = [p["seq"] for _, p in client.calls]
    assert seqs == [1, 1], "a retry must reuse the seq so the grader dedupes it"


def test_timeout_is_terminal_uncharged_and_caps_the_action(tmp_path):
    client = FakeClient({"/tool/correctness": [TIMEOUT]})
    proxy = make_proxy(tmp_path, client)
    ok, text = run(proxy.check("correctness", GOOD))
    # Same treatment as any infra failure before the cap: unavailable, not charged, nothing cached.
    assert not ok and "check unavailable (infrastructure); not counted against your budget" in text
    assert proxy.used["correctness"] == 0 and proxy.unavailable["correctness"] == 1
    assert len(client.calls) == 1, "a timeout must not be retried"
    ok, text = run(proxy.check("correctness", WRONG))
    assert not ok and "timed out on an earlier correctness check" in text and "not counted" in text
    assert len(client.calls) == 1 and proxy.unavailable["correctness"] == 2 and proxy.used["correctness"] == 0
    ok, _ = run(proxy.check("performance", GOOD))
    assert ok and len(client.calls) == 2, "the cap is per action"
    assert [e.get("kind") for e in proxy.log.events if e["event"] == "check"] == ["infra", "timeout_cap", "ok"]
    metrics = proxy.metrics()
    assert metrics["timeouts"]["correctness"] == 1 and metrics["checks_inflight"] == 0


def test_timeout_cap_resets_after_an_ok_result(tmp_path):
    ok_reply = Result("ok", 200, {"correct": False})
    client = FakeClient({"/tool/correctness": [TIMEOUT, ok_reply, TIMEOUT, TIMEOUT, ok_reply]})
    proxy = make_proxy(tmp_path, client, proxy_kwargs={"max_consecutive_timeouts": 2})
    results = [run(proxy.check("correctness", f"{WRONG} {i}"))[0] for i in range(5)]
    # timeout (1), ok (reset to 0), timeout (1), timeout (2), then capped without a call
    assert results == [False, True, False, False, False]
    assert len(client.calls) == 4
    assert proxy.consecutive_timeouts["correctness"] == 2 and proxy.timeouts["correctness"] == 3


def test_grader_error_reply_does_not_reset_the_cap(tmp_path):
    error_reply = Result("ok", 200, {"status": "error", "detail": "profiling timeout"})
    client = FakeClient({"/tool/correctness": [TIMEOUT, error_reply, TIMEOUT]})
    proxy = make_proxy(tmp_path, client, proxy_kwargs={"max_consecutive_timeouts": 2})
    for i in range(4):
        run(proxy.check("correctness", f"{WRONG} {i}"))
    assert len(client.calls) == 3 and proxy.consecutive_timeouts["correctness"] == 2


def test_late_failure_near_the_clamped_timeout_counts_as_a_timeout(tmp_path):
    import time as _time

    class Slow(FakeClient):
        def call(self, method, path, payload=None):
            _time.sleep(0.3)
            return super().call(method, path, payload)

    client = Slow({"/tool/correctness": [Result("infra", 502, {}, "HTTP 502")]})
    proxy = make_proxy(tmp_path, client)
    proxy.arm(0.3)
    run(proxy.check("correctness", GOOD))
    assert proxy.consecutive_timeouts["correctness"] == 1


def test_no_grader_call_after_the_episode_is_done_or_closed(tmp_path):
    client = FakeClient()
    proxy = make_proxy(tmp_path, client)
    proxy.done.set()
    ok, text = run(proxy.check("correctness", GOOD))
    assert not ok and "episode is over" in text and client.calls == []
    proxy = make_proxy(tmp_path, client)
    proxy.close()
    ok, text = run(proxy.check("performance", GOOD))
    assert not ok and "episode is over" in text and client.calls == []
    assert proxy.log.events == [], "nothing is written to a closed episode log"


def test_checks_queued_behind_a_stuck_check_are_dropped_when_the_episode_closes(tmp_path):
    import threading

    release = threading.Event()

    class Stuck(FakeClient):
        def call(self, method, path, payload=None):
            if not self.calls:
                release.wait(5)
            return super().call(method, path, payload)

    client = Stuck()
    proxy = make_proxy(tmp_path, client)

    async def scenario():
        first = asyncio.create_task(proxy.check("correctness", GOOD))
        await asyncio.sleep(0.05)
        queued = asyncio.create_task(proxy.check("correctness", WRONG))
        await asyncio.sleep(0.05)
        assert proxy.metrics()["checks_inflight"] == 1
        proxy.close()
        release.set()
        return await first, await queued

    (ok1, _), (ok2, text2) = run(scenario())
    assert ok1 and not ok2 and "episode is over" in text2
    assert len(client.calls) == 1 and proxy.inflight == 0
    assert proxy.log.events == [], "the late result of the in-flight check is not logged after close"


def test_grader_call_timeout_is_clamped_to_the_remaining_wall_time(tmp_path):
    client = FakeClient(timeout=900.0)
    proxy = make_proxy(tmp_path, client)
    run(proxy.check("correctness", f"{GOOD} 0"))
    assert client.timeouts[-1] == 900.0, "unarmed: the client default"
    proxy.arm(100.0)
    run(proxy.check("correctness", f"{GOOD} 1"))
    assert 99.0 < client.timeouts[-1] <= 100.0
    proxy.arm(5000.0)
    run(proxy.check("correctness", f"{GOOD} 2"))
    assert client.timeouts[-1] == 900.0, "never longer than the client default"
    proxy.arm(-1.0)
    ok, text = run(proxy.check("correctness", f"{GOOD} 3"))
    assert not ok and "time limit has passed" in text and len(client.calls) == 3


def test_counters_need_passing_correctness_and_501_is_not_charged(tmp_path):
    client = FakeClient({"/tool/counters": [Result("unsupported", 501, {}, "HTTP 501")]})
    proxy = make_proxy(tmp_path, client)
    ok, text = run(proxy.check("counters", GOOD))
    assert not ok and "passing correctness" in text and not client.calls
    run(proxy.check("correctness", GOOD))
    ok, text = run(proxy.check("counters", GOOD))
    assert not ok and "unavailable" in text and "not counted" in text
    assert proxy.used["counters"] == 0


def test_grader_side_error_is_unavailable_not_charged(tmp_path):
    error = {"status": "error", "stage": "counters", "exit": -9, "detail": "profiling pass exceeded 180s"}
    for body in (error, {"summary": json.dumps(error)}):
        client = FakeClient({"/tool/counters": [Result("ok", 200, body)]})
        proxy = make_proxy(tmp_path, client)
        run(proxy.check("correctness", GOOD))
        ok, text = run(proxy.check("counters", GOOD))
        assert not ok and "profiling pass exceeded 180s" in text and "not counted" in text
        assert proxy.used["counters"] == 0 and proxy.unavailable["counters"] == 1
    assert cc_runner.grader_error({"compiled": False, "status": "error", "compile_error": "x"}) is None


def test_candidate_crash_scored_as_failed_correctness_is_a_charged_verdict(tmp_path):
    body = {"status": "error", "compiled": True, "correct": False, "score": 0.0,
            "reason": "Expected exactly one ARENA_EVAL_RESULT= line; found 0",
            "summary": "correctness: FAIL\nExpected exactly one ARENA_EVAL_RESULT= line; found 0"}
    assert cc_runner.grader_error(body) is None
    client = FakeClient({"/tool/correctness": [Result("ok", 200, body)]})
    proxy = make_proxy(tmp_path, client)
    ok, text = run(proxy.check("correctness", GOOD))
    assert ok and "correctness: FAIL" in text and "unavailable" not in text
    assert proxy.used["correctness"] == 1 and proxy.unavailable["correctness"] == 0 and not proxy.passed
    (reply,) = proxy.replies
    assert reply["charged"] and reply["passed"] is False and reply["reply"] == body


def test_null_method_consistency_is_not_a_mismatch():
    assert cc_runner.perf_speedup({"speedup_geomean": 1.2, "method_consistent": None}) == 1.2
    failed = {"compiled": True, "correct": True, "method_consistent": None, "speedup_geomean": 0,
              "perf_error": "candidate performance: 1 case(s) failed", "failed_cases": ["s4096_l1024"],
              "perf_retries": 3}
    assert cc_runner.perf_speedup(failed) is None and cc_runner.grader_error(failed) is None


def test_counters_disabled_in_run(tmp_path):
    proxy = make_proxy(tmp_path, FakeClient(), counters_enabled=False)
    run(proxy.check("correctness", GOOD))
    ok, text = run(proxy.check("counters", GOOD))
    assert not ok and "unavailable in this run" in text


def test_compile_budget(tmp_path):
    proxy = make_proxy(tmp_path, FakeClient(), budgets={"compile": 1})
    assert proxy.compile_grant("a")["ok"]
    assert not proxy.compile_grant("b")["ok"]


def test_negative_budgets_mean_no_cap(tmp_path):
    client = FakeClient()
    proxy = make_proxy(tmp_path, client, budgets={"compile": -1, "correctness": -1, "performance": -1})
    for i in range(30):
        assert proxy.compile_grant(f"s{i}")["ok"]
    assert proxy.compile_grant("last")["text"] == "compile 31 (no cap)"
    for i in range(12):
        ok, text = run(proxy.check("performance", f"{GOOD} {i}"))
        assert ok and text.startswith(f"performance check {i + 1} (no cap) on MI355X:")
    for i in range(15):
        assert run(proxy.check("correctness", f"{GOOD} {i}"))[0]
    assert proxy.used["performance"] == 12 and proxy.used["correctness"] == 15 and len(client.calls) == 27
    assert "performance 12 (no cap)" in proxy.status_text()


def test_uncapped_prompt_run_script_and_system_prompt(tmp_path):
    proxy = make_proxy(tmp_path, FakeClient(), budgets={"compile": -1, "correctness": -1, "performance": -1},
                       max_turns=-1, wall_s=3600)
    spec = proxy.spec
    ws = Path(spec.workspace_dir)
    (ws / "README.md").write_text("# t2h/x/y\n\nintro\n")
    prompt = cc_runner.build_prompt(ws, wall_s=3600, max_calls=-1, unlimited_checks=True)
    assert "60 minutes of wall clock in total and a fixed context window; there is no limit on model calls" in prompt
    checks = prompt.split("Candidate checks")[1].split("Hardware and implementation reference")[0]
    assert "(up to" not in checks and "calls left" not in prompt
    assert "There is no per-check limit" in checks
    capped = cc_runner.build_prompt(ws, wall_s=2400, max_calls=80, unlimited_checks=False)
    assert capped == cc_runner.build_prompt(ws, wall_s=2400, max_calls=80)
    assert "there is no limit on model calls" in cc_runner.system_append(spec)
    with tarfile.open(fileobj=io.BytesIO(cc_runner.home_tar(spec, "eval-token", prompt))) as tar:
        script = tar.extractfile(".cc/run.sh").read().decode()
    assert "--max-turns" not in script and "timeout -s TERM -k 15 3600 claude" in script
    proxy.spec.max_turns = 80
    with tarfile.open(fileobj=io.BytesIO(cc_runner.home_tar(proxy.spec, "eval-token", prompt))) as tar:
        assert "--max-turns 80 --dangerously-skip-permissions" in tar.extractfile(".cc/run.sh").read().decode()


def test_proxy_rejects_wrong_token_and_unknown_route(tmp_path):
    proxy = make_proxy(tmp_path, FakeClient())
    bad = cc_http.Request("POST", "/check", "HTTP/1.1", [("authorization", "Bearer nope")], b"{}")
    assert b"401" in run(proxy.handle(bad)).split(b"\r\n", 1)[0]
    unknown = cc_http.Request("POST", "/tool/correctness", "HTTP/1.1", [("authorization", f"Bearer {proxy.token}")],
                              b"{}")
    with pytest.raises(cc_http.HTTPError):
        run(proxy.handle(unknown))


def test_grader_log_events_carry_no_code(tmp_path):
    proxy = make_proxy(tmp_path, FakeClient())
    run(proxy.check("correctness", GOOD))
    assert GOOD not in json.dumps(proxy.log.events)


def test_spec_rejects_unrendered_or_forbidden_workspace(tmp_path):
    with pytest.raises(cc_http.HTTPError):
        cc_runner.EpisodeSpec.from_json({"episode": "e", "task_id": "t", "task_version": "v",
                                         "workspace_dir": str(tmp_path), "gateway_url": "u",
                                         "gateway_token": "x", "model": "m"})
    with pytest.raises(cc_workspace.IsolationError):
        cc_runner.EpisodeSpec.from_json({"episode": "e", "task_id": "t", "task_version": "v",
                                         "workspace_dir": "/data/hip_ref/x", "gateway_url": "u",
                                         "gateway_token": "x", "model": "m"})


def test_spec_repr_hides_token(tmp_path):
    proxy = make_proxy(tmp_path, FakeClient())
    assert SECRET not in repr(proxy.spec) and "gateway_token" not in proxy.spec.public()


@pytest.mark.parametrize("path,allowed", [
    ("/e/ep1/v1/messages", True),
    ("/e/ep1/v1/messages/../../../episodes", False),
    ("/e/ep1/v1/messages%2F..%2Fx", False),
    ("/e/ep1/v1/messages/count_tokens", True),
    ("/e/ep2/v1/messages", False),
    ("/episodes", False),
    ("/sessions/x/samples", False),
    ("/e/ep1/../../episodes", False),
])
def test_forwarder_allowlist(tmp_path, path, allowed):
    proxy = make_proxy(tmp_path, FakeClient())
    forwarder = cc_runner.GatewayForwarder(proxy.spec, NullLog())
    assert forwarder.allowed("POST", path) is allowed
    assert forwarder.allowed("GET", "/e/ep1/v1/messages") is False


def test_proxy_denials_reach_node_denial_log(tmp_path):
    proxy = make_proxy(tmp_path, FakeClient())
    proxy.denial_log = NullLog()
    auth = [("authorization", f"Bearer {proxy.token}")]
    run(proxy.handle(cc_http.Request("POST", "/check", "HTTP/1.1", [("authorization", "Bearer nope")], b"{}")))
    for request in (cc_http.Request("GET", "/check", "HTTP/1.1", auth, b""),
                    cc_http.Request("POST", "/sessions/x/samples", "HTTP/1.1", auth, b"{}")):
        with pytest.raises(cc_http.HTTPError):
            run(proxy.handle(request))
    reasons = [e["reason"] for e in proxy.denial_log.events]
    assert reasons == ["token", "method", "route"] and proxy.denials == 3
    assert all(e["episode"] == "ep1" for e in proxy.denial_log.events)
    assert proxy.token not in json.dumps(proxy.denial_log.events + proxy.log.events)


def test_forwarder_denies_and_logs_over_unix_socket(tmp_path):
    proxy = make_proxy(tmp_path, FakeClient())
    denials = NullLog()
    forwarder = cc_runner.GatewayForwarder(proxy.spec, NullLog(), denial_log=denials)
    sock = str(tmp_path / "gw.sock")
    probes = [b"GET /sessions/s1/samples HTTP/1.1\r\nHost: x\r\n\r\n",
              b"POST /flush_cache HTTP/1.1\r\nHost: x\r\nContent-Length: 0\r\n\r\n",
              b"POST /e/ep1/v1/messages/../../../episodes HTTP/1.1\r\nHost: x\r\nContent-Length: 0\r\n\r\n",
              b"garbage\r\n\r\n"]

    async def main():
        server = await asyncio.start_unix_server(forwarder, path=sock)
        statuses = []
        async with server:
            for probe in probes:
                reader, writer = await asyncio.open_unix_connection(sock)
                writer.write(probe)
                await writer.drain()
                statuses.append((await reader.read()).split(b"\r\n", 1)[0])
                writer.close()
        return statuses

    statuses = run(main())
    assert all(b" 403 " in s for s in statuses[:3]), statuses
    assert b" 502 " in statuses[3] or b" 400 " in statuses[3], statuses
    assert [e["event"] for e in denials.events] == ["gateway_denied"] * 4
    assert [e["path"] for e in denials.events[:3]] == ["/sessions/s1/samples", "/flush_cache",
                                                       "/e/ep1/v1/messages/../../../episodes"]
    assert denials.events[3]["reason"] == "malformed request" and forwarder.denials == 4


def test_socket_bind_guard(tmp_path):
    root = str(tmp_path / "socks")
    cc_workspace.container_args("c", "img", 10001, 10001, fwd_dir=f"{root}/ep1", sock_root=root)
    for bad in (f"{root}/ep1/../..:/fwd:ro", f"{root}/ep1:/fwd", "/home/yuankach:/fwd:ro",
                "/shared_inference/x:/fwd:ro", f"{root}:/fwd:ro"):
        args = ["docker", "run", "--rm", "-v", bad, "img"]
        with pytest.raises(cc_workspace.IsolationError):
            cc_workspace.check_docker_args(args, sock_root=root)


# From a real gfx950 build of tests/kernels/relu6_good.hip (cpp_extension, verbose ninja output).
REMARKS = """\
src/kernel.hip:7:1: remark: Function Name: _Z10relu6_vec4PK15HIP_vector_typeIfLj4EEPS0_l [-Rpass-analysis=kernel-resource-usage]
    7 | __global__ void __launch_bounds__(256) relu6_vec4(const float4* __restrict__ x, float4* __restrict__ out, int64_t n4) {
      | ^
src/kernel.hip:7:1: remark:     TotalSGPRs: 18 [-Rpass-analysis=kernel-resource-usage]
src/kernel.hip:7:1: remark:     VGPRs: 12 [-Rpass-analysis=kernel-resource-usage]
src/kernel.hip:7:1: remark:     AGPRs: 0 [-Rpass-analysis=kernel-resource-usage]
src/kernel.hip:7:1: remark:     ScratchSize [bytes/lane]: 0 [-Rpass-analysis=kernel-resource-usage]
src/kernel.hip:7:1: remark:     Dynamic Stack: False [-Rpass-analysis=kernel-resource-usage]
src/kernel.hip:7:1: remark:     Occupancy [waves/SIMD]: 8 [-Rpass-analysis=kernel-resource-usage]
src/kernel.hip:7:1: remark:     SGPRs Spill: 0 [-Rpass-analysis=kernel-resource-usage]
src/kernel.hip:7:1: remark:     VGPRs Spill: 0 [-Rpass-analysis=kernel-resource-usage]
src/kernel.hip:7:1: remark:     LDS Size [bytes/block]: 0 [-Rpass-analysis=kernel-resource-usage]
      | ^
"""


def test_resource_remarks_parse_and_report():
    kernels = aka_eval.parse_resource_remarks(REMARKS + REMARKS)
    assert kernels == [{"name": "_Z10relu6_vec4PK15HIP_vector_typeIfLj4EEPS0_l", "sgpr": 18, "vgpr": 12, "agpr": 0,
                        "scratch": 0, "dynamic_stack": "False", "occupancy": 8, "sgpr_spill": 0, "vgpr_spill": 0,
                        "lds": 0}]
    report = aka_eval.resource_report(kernels)
    assert "VGPR 12" in report and "SGPR 18" in report and "LDS 0 B" in report and "occ_lds" not in report
    with_lds = aka_eval.resource_report([{**kernels[0], "lds": 4096}])
    assert "occ_lds 32 workgroups/CU" in with_lds  # 4096 B rounds up to 5120 B of the 160 KiB LDS
    assert aka_eval.resource_report([]).startswith("resources: no device kernels")


def test_compile_requests_the_clang17_abi(tmp_path, monkeypatch):
    """`aka-eval compile` passes -fclang-abi-compat=17 to hipcc (extra_cuda_cflags), so const_data_ptr<T>() links
    against libtorch's export."""
    import subprocess
    import types

    calls = []

    def fake_run(argv, **kwargs):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 1, stdout="", stderr="error: stop here\n")

    audit = types.ModuleType("aka_audit")
    audit.PolicyError = type("PolicyError", (Exception,), {})
    audit.audit_hip_sources = lambda sources, name: None
    monkeypatch.setitem(sys.modules, "aka_audit", audit)
    monkeypatch.setattr(aka_eval, "BUILD_ROOT", tmp_path)
    monkeypatch.setattr(aka_eval.subprocess, "run", fake_run)
    ok, text = aka_eval.compile_candidate("// kernel")
    assert not ok and text.startswith("compile: FAIL")
    (argv,) = calls
    assert argv[1:3] == ["-c", aka_eval.BUILD_SCRIPT]
    cflags = argv[6:]
    assert "-fclang-abi-compat=17" in cflags and "-O3" in cflags and aka_eval.REMARK_FLAG in cflags
    assert "extra_cuda_cflags=sys.argv[4:]" in aka_eval.BUILD_SCRIPT


def test_stream_metrics():
    stream = "\n".join([
        json.dumps({"type": "system", "subtype": "init"}),
        json.dumps({"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Bash"},
                                                                 {"type": "text", "text": "x"}]}}),
        json.dumps({"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Write"}]}}),
        "not json",
        json.dumps({"type": "result", "subtype": "success", "num_turns": 2, "is_error": False}),
    ])
    metrics = cc_runner.stream_metrics(stream)
    assert metrics["assistant_messages"] == 2
    assert metrics["tool_calls"] == {"Bash": 1, "Write": 1}
    assert metrics["result"]["num_turns"] == 2 and metrics["stream_parse_errors"] == 1


def test_claude_env_and_run_script_carry_no_secret(tmp_path):
    proxy = make_proxy(tmp_path, FakeClient())
    env = cc_runner.claude_env(proxy.spec)
    assert SECRET not in json.dumps(env)
    assert env["ANTHROPIC_BASE_URL"].endswith("/e/ep1")
    assert "gw_token" in cc_runner.RUN_SH
    for invoke in (cc_runner.RUN_SH_SINGLE, cc_runner.RUN_SH_RESUME):
        assert "--disallowedTools" in invoke and SECRET not in invoke


def _home_files(spec) -> dict:
    with tarfile.open(fileobj=io.BytesIO(cc_runner.home_tar(spec, "evtok", "PROMPT"))) as tar:
        return {m.name: tar.extractfile(m).read().decode() for m in tar if m.isfile()}


def test_time_resume_run_script(tmp_path):
    spec = make_proxy(tmp_path, FakeClient()).spec
    spec.wall_s, spec.final_s = 7200, 180.0
    single = _home_files(spec)
    assert "--no-session-persistence" in single[".cc/run.sh"] and ".cc/continue.md" not in single
    spec.time_resume = True
    files = _home_files(spec)
    script = files[".cc/run.sh"]
    assert "--no-session-persistence" not in script
    assert "deadline=$(( start + 7200 )); hard=$(( start + 7380 ))" in script
    assert "--session-id /home/agent/.cc/prompt.md" in script and "--resume /tmp/cc/continue.md" in script
    assert "[ $remaining -ge 600 ] || break" in script and "[ $n -lt 20 ]" in script
    assert files[".cc/continue.md"].startswith("About {MINUTES} minutes of the wall-clock budget remain")
    assert cc_runner.time_budget_continuation(5999).startswith("About 99 minutes")
    assert "at least 5 minutes before the budget expires" in cc_runner.time_budget_continuation(5999)


def test_budgets_reach_prompt_and_system_prompt(tmp_path):
    proxy = make_proxy(tmp_path, FakeClient())
    spec = proxy.spec
    spec.wall_s, spec.max_turns = 1200, 40
    ws = Path(spec.workspace_dir)
    (ws / "README.md").write_text("# t2h/x/y\n\nintro\n")
    prompt = cc_runner.build_prompt(ws, wall_s=spec.wall_s, max_calls=spec.max_turns)
    assert "20 minutes of wall clock and 40 model calls" in prompt
    assert prompt.index("Budget (hard limits") < prompt.index("Task instructions from README.md")
    assert "run `aka-eval compile`" in prompt and "`aka-eval correctness` passes" in prompt
    assert "10 minutes of wall clock and 12 model calls" in cc_runner.build_prompt(ws, wall_s=600, max_calls=12)

    append = cc_runner.system_append(spec)
    assert "20 minutes of wall clock and 40 model calls" in append
    assert "don't need to wrap up early" in append and "Context management" in append
    script = cc_runner.RUN_SH_SINGLE.format(wall=1200, max_turns="--max-turns 40 ", tools=cc_runner.TOOLS,
                                            disallowed=cc_runner.DISALLOWED_TOOLS)
    assert '--append-system-prompt "$(cat /home/agent/.cc/system_append.md)"' in script
    with tarfile.open(fileobj=io.BytesIO(cc_runner.home_tar(spec, "eval-token", prompt))) as tar:
        assert tar.extractfile(".cc/system_append.md").read().decode() == append
        assert tar.extractfile(".cc/prompt.md").read().decode() == prompt


def test_kb_off_episode_hides_every_kb_pointer(tmp_path):
    from cc_workspace import KB_POINTER  # noqa: PLC0415

    proxy = make_proxy(tmp_path, FakeClient())
    ws = Path(proxy.spec.workspace_dir)
    (ws / "README.md").write_text(f"# t2h/x/y\n\nintro\n\n{KB_POINTER}## Interface\n\nrun\n")
    assert "/kb" in cc_runner.build_prompt(ws)
    assert "/kb" not in cc_runner.build_prompt(ws, with_kb=False)

    def readme(data):
        with tarfile.open(fileobj=io.BytesIO(data)) as tar:
            return tar.extractfile("README.md").read().decode()

    assert "/kb" in readme(cc_runner.workspace_tar(ws))
    off = readme(cc_runner.workspace_tar(ws, with_kb=False))
    assert "/kb" not in off and "## Interface" in off
    body = {"episode": "e", "task_id": "t", "task_version": "v", "workspace_dir": str(ws), "gateway_url": "u",
            "gateway_token": "x", "model": "m", "kb": False, "prompt": "see /kb/INDEX.md"}
    with pytest.raises(cc_http.HTTPError):
        cc_runner.EpisodeSpec.from_json(body)
    assert cc_runner.EpisodeSpec.from_json({**body, "prompt": ""}).kb is False


# ---------------------------------------------------------------- best kernel (track_best)


def perf(speedup):
    return Result("ok", 200, {"compiled": True, "speedup_geomean": speedup, "method_consistent": True, "cases": {}})


def test_performance_runs_correctness_first_and_skips_wrong_code(tmp_path):
    client = FakeClient({"/tool/performance": [perf(2.1)]})
    proxy = make_proxy(tmp_path, client, track_best=True)
    ok, text = run(proxy.check("performance", WRONG))
    assert ok and "correctness check 1/10" in text and "performance not run" in text
    assert proxy.used == {**proxy.used, "correctness": 1, "performance": 0}
    ok, text = run(proxy.check("performance", GOOD))
    assert ok and "correctness check 2/10" in text and "performance check 1/4" in text
    assert "speedup 2.100x -> score 0.500" in text and "Best correct kernel so far: 2.100x" in text
    assert [path for path, _ in client.calls] == ["/tool/correctness", "/tool/correctness", "/tool/performance"]


def test_best_is_the_fastest_correct_timed_kernel(tmp_path):
    client = FakeClient({"/tool/performance": [perf(3.0), perf(1.5), perf(9.0)]})
    proxy = make_proxy(tmp_path, client, track_best=True)
    run(proxy.check("performance", GOOD + " a"))
    run(proxy.check("performance", GOOD + " b"))
    best = proxy.best()
    assert best[1] == GOOD + " a" and best[2] == 3.0
    assert proxy.metrics()["best"]["speedup"] == 3.0
    # a fast but wrong kernel never becomes best (its performance check is not even sent)
    run(proxy.check("performance", WRONG + " fast"))
    assert proxy.best()[1] == GOOD + " a"


def test_perf_before_correctness_counts_once_correct(tmp_path):
    client = FakeClient({"/tool/performance": [perf(2.0)]})
    proxy = make_proxy(tmp_path, client, track_best=True)
    run(proxy._check("performance", GOOD))
    assert proxy.best() is None
    run(proxy.check("correctness", GOOD))
    assert proxy.best()[2] == 2.0


def test_errored_perf_reply_is_not_a_speedup():
    assert cc_runner.perf_speedup({"speedup_geomean": 2.0, "error": "performance_error | x"}) is None
    assert cc_runner.perf_speedup({"speedup_geomean": 2.0, "method_consistent": False}) is None
    assert cc_runner.perf_speedup({"summary": json.dumps({"speedup_geomean": 1.7})}) == 1.7


def test_without_track_best_performance_is_unchanged(tmp_path):
    client = FakeClient({"/tool/performance": [perf(2.0)]})
    proxy = make_proxy(tmp_path, client)
    ok, text = run(proxy.check("performance", WRONG))
    assert ok and "performance check 1/4" in text and "correctness" not in text
    assert proxy.best() is None and "best" not in proxy.metrics()


def test_prompt_states_best_grading(tmp_path):
    ws = tmp_path / "ws"
    (ws / "solution").mkdir(parents=True)
    (ws / "README.md").write_text("# t2h/x/y\nDo it.\n")
    plain = cc_runner.build_prompt(ws)
    best = cc_runner.build_prompt(ws, best_graded=True)
    assert "Only the final solution/kernel.hip is graded" in plain and "Grading:" not in plain
    assert "the better of two kernels is graded" in best and "Only the final" not in best


UNLIMITED = {"compile": None, "correctness": None, "performance": None, "counters": 1}


def test_unlimited_budgets_never_exhaust_and_say_so(tmp_path):
    client = FakeClient()
    proxy = make_proxy(tmp_path, client, budgets=UNLIMITED)
    for i in range(25):
        ok, text = run(proxy.check("correctness", f"{GOOD} {i}"))
        assert ok and f"correctness check {i + 1} (no cap) on MI355X" in text
    assert len(client.calls) == 25
    assert proxy.status_text() == "budgets used: compile 0 (no cap), correctness 25 (no cap), performance 0 (no cap), counters 0/1"
    assert all(proxy.compile_grant(f"sha{i}")["ok"] for i in range(30))


def test_uncapped_calls_reach_prompt_system_prompt_and_claude(tmp_path):
    proxy = make_proxy(tmp_path, FakeClient(), budgets=UNLIMITED)
    spec = proxy.spec
    spec.wall_s, spec.max_turns = 3600, 0
    ws = Path(spec.workspace_dir)
    (ws / "README.md").write_text("# t2h/x/y\n\nintro\n")
    prompt = cc_runner.build_prompt(ws, wall_s=3600, max_calls=0, best_graded=True, unlimited_checks=True)
    assert "60 minutes of wall clock in total" in prompt and "no limit on model calls" in prompt
    checks = prompt.split("Candidate checks")[1].split("Hardware and implementation reference")[0]
    assert "up to" not in checks and "There is no per-check limit" in checks
    assert "there is no limit on model calls" in cc_runner.system_append(spec)
    with tarfile.open(fileobj=io.BytesIO(cc_runner.home_tar(spec, "eval-token", prompt))) as tar:
        assert "--max-turns" not in tar.extractfile(".cc/run.sh").read().decode()


def test_agent_env_lifts_check_caps(monkeypatch):
    import hip_cc_agent  # noqa: PLC0415

    monkeypatch.setenv("CC_CHECKS_UNLIMITED", "1")
    assert hip_cc_agent._budgets({"CC_CHECKS_UNLIMITED": "1"}) == UNLIMITED
    assert hip_cc_agent._budgets({})["correctness"] == 10


def test_flydsl_bundle_matches_between_host_and_container(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    (ws / "solution" / "lib" / "__pycache__").mkdir(parents=True)
    (ws / "solution" / "kernel.py").write_text("def run(): pass\n")
    (ws / "solution" / "lib" / "ops.py").write_text("X = 1\n")
    (ws / "solution" / "lib" / "__pycache__" / "ops.cpython-312.pyc").write_text("junk")
    (ws / "README.md").write_text("# x\n")
    files = {p.relative_to(ws).as_posix(): p.read_text() for p in ws.rglob("*") if p.is_file()}
    bundle = cc_workspace.solution_code(files, "solution/kernel.py")
    assert bundle.startswith(cc_workspace.BUNDLE_HEADER)
    assert set(json.loads(bundle[len(cc_workspace.BUNDLE_HEADER):])["files"]) == {"kernel.py", "lib/ops.py"}
    assert cc_workspace.solution_code(files, "solution/kernel.hip") is None
    monkeypatch.setattr(aka_eval, "WORKSPACE", ws)
    monkeypatch.setattr(aka_eval, "LANGUAGE", "flydsl")
    assert aka_eval.read_code() == bundle
    monkeypatch.setattr(aka_eval, "SOURCE", ws / "solution" / "kernel.py")
    monkeypatch.setattr(aka_eval, "BUILD_ROOT", tmp_path / "build")
    ok, text = aka_eval.compile_flydsl(bundle)
    assert not ok and "one flat package; lib/ops.py" in text


@pytest.mark.skipif(not (cc_workspace.AKA_V3_ROOT / "tasks").is_dir(), reason="pinned AKA v3 export not mounted")
def test_flydsl_workspace_starts_from_the_baseline(tmp_path):
    task_id = "flydsl/normalization/softmax/f32_n1024"
    files = cc_workspace.render_flydsl_workspace(task_id, tmp_path / "ws", task_version="755f8e174dd8")
    assert "solution/kernel.py" in files and "_aka_eval/evaluate.py" in files
    baseline = cc_workspace.v3_task_dir(task_id) / "baseline" / "kernel.py"
    assert (tmp_path / "ws" / "solution" / "kernel.py").read_text() == baseline.read_text()
    contract = json.loads((tmp_path / "ws" / "_aka_eval" / "contract.json").read_text())
    assert "baseline" not in contract and all("seeds" not in c for c in contract["cases"])
    assert "/opt/cc/bin/aka-eval" in (tmp_path / "ws" / "_aka_eval" / "evaluate.py").read_text()


RUN_OK = {"exit_code": 0, "stdout": "max abs err 0.0\n", "stderr": "", "wall_s": 3.25, "timed_out": False,
          "truncated": False, "stdout_chars": 16, "stderr_chars": 0, "queue_s": 0.2, "task_id": "t2h/x/y",
          "episode": "ep1", "gpu": "0"}


def test_run_on_gpu_sends_the_contract_payload(tmp_path):
    client = FakeClient({"/run": [Result("ok", 200, RUN_OK)]})
    proxy = make_proxy(tmp_path, client, gpu_run=True)
    files = {"kernel.py": "def run(): pass\n", "scratch/check.py": "print(1)\n"}
    ok, text = run(proxy.run_on_gpu(files, "python3 scratch/check.py", 120))
    assert ok and text.startswith("run on MI355X: exit 0 in 3.2 s") and "max abs err 0.0" in text
    ((path, payload),) = client.calls
    assert path == "/run" and payload == {"episode": "ep1", "task_id": "t2h/x/y", "task_version": "v",
                                          "files": files, "cmd": "python3 scratch/check.py", "timeout_s": 120}
    assert client.timeouts == [120 + cc_runner.RUN_QUEUE_ALLOWANCE_S]
    assert proxy.metrics()["runs"]["ok"] == 1 and proxy.used == {k: 0 for k in proxy.used}
    (event,) = [e for e in proxy.log.events if e["event"] == "run"]
    assert event["exit_code"] == 0 and event["queue_s"] == 0.2


def test_run_on_gpu_is_off_unless_enabled_and_validates_before_sending(tmp_path):
    client = FakeClient()
    proxy = make_proxy(tmp_path, client)
    assert run(proxy.run_on_gpu({"kernel.py": ""}, "true", 10)) == (False, "aka-eval run is not available in this run")
    proxy = make_proxy(tmp_path, client, gpu_run=True)
    for files, cmd, timeout, why in [
            ({"kernel.py": ""}, "", 10, "non-empty"), ({"kernel.py": ""}, "x" * (16 * 1024 + 1), 10, "16 KiB"),
            ({"scratch/a.py": ""}, "true", 10, "no solution/kernel"),
            ({"kernel.py": "", "../a.py": ""}, "true", 10, "not a plain relative path"),
            ({"kernel.py": "", ".hidden/a.py": ""}, "true", 10, "not a plain relative path"),
            ({"kernel.py": "", **{f"f{i}.py": "" for i in range(256)}}, "true", 10, "at most 256"),
            ({"kernel.py": "x" * (4 * 1024 * 1024 + 1)}, "true", 10, "4 MiB"),
            ({"kernel.py": ""}, "true", 601, "1-600 s"), ({"kernel.py": ""}, "true", "x", "whole number")]:
        ok, text = run(proxy.run_on_gpu(files, cmd, timeout))
        assert not ok and text.startswith("run not sent") and why in text, (why, text)
    assert client.calls == []


def test_run_on_gpu_reports_signals_timeouts_and_route_truncation(tmp_path):
    killed = {**RUN_OK, "exit_code": -11, "stdout": "", "stderr": "Segmentation fault"}
    timed_out = {**RUN_OK, "exit_code": -9, "timed_out": True, "wall_s": 60.0}
    cut = {**RUN_OK, "truncated": True, "stdout_chars": 90000, "queue_s": 42.0}
    client = FakeClient({"/run": [Result("ok", 200, killed), Result("ok", 200, timed_out), Result("ok", 200, cut)]})
    proxy = make_proxy(tmp_path, client, gpu_run=True)
    files = {"kernel.py": ""}
    ok, text = run(proxy.run_on_gpu(files, "python3 a.py", 60))
    assert ok and text.startswith("run on MI355X: exit -11 (killed by signal 11)") and "Segmentation fault" in text
    ok, text = run(proxy.run_on_gpu(files, "sleep 999", 60))
    assert ok and text.startswith("run on MI355X: timed out after 60 s")
    ok, text = run(proxy.run_on_gpu(files, "python3 a.py", 60))
    assert "after 42 s waiting for the GPU" in text and "stdout 90000 chars" in text
    runs = proxy.metrics()["runs"]
    assert runs["ok"] == 3 and runs["timed_out"] == 1 and runs["nonzero_exit"] == 1


def test_run_on_gpu_retries_an_executor_error_once_and_passes_400s_through(tmp_path):
    error = Result("ok", 200, {"status": "error", "error": "executor lost the GPU"})
    client = FakeClient({"/run": [error, Result("ok", 200, RUN_OK)]})
    proxy = make_proxy(tmp_path, client, gpu_run=True)
    ok, text = run(proxy.run_on_gpu({"kernel.py": ""}, "true", 10))
    assert ok and len(client.calls) == 2 and [e["event"] for e in proxy.log.events] == ["run_retry", "run"]
    client = FakeClient({"/run": [error]})
    proxy = make_proxy(tmp_path, client, gpu_run=True)
    ok, text = run(proxy.run_on_gpu({"kernel.py": ""}, "true", 10))
    assert not ok and "nothing ran" in text and len(client.calls) == 2 and proxy.runs["unavailable"] == 1
    client = FakeClient({"/run": [Result("rejected", 400, {"error": "unknown task_version"})]})
    proxy = make_proxy(tmp_path, client, gpu_run=True)
    ok, text = run(proxy.run_on_gpu({"kernel.py": ""}, "true", 10))
    assert not ok and text == "run rejected (HTTP 400: unknown task_version); nothing ran"


def test_correctness_failure_detail_reaches_the_model_whole(tmp_path):
    detail = "\n".join(f"case_{i:04d}: out max abs err {i}.5 at [0, {i}] (bound 1e-2)" for i in range(140))
    assert 7000 < len(detail) < 8200
    summary = "correctness: FAIL (3/5 cases)\n" + detail
    client = FakeClient({"/tool/correctness": [Result("ok", 200, {"passed": False, "summary": summary})]})
    proxy = make_proxy(tmp_path, client)
    ok, text = run(proxy.check("correctness", WRONG))
    assert ok and text.endswith(summary) and len(text) < aka_eval.OUTPUT_CAP
    assert aka_eval.cap_output("correctness", text) == text
    assert aka_eval.OUTPUT_CAP < cc_runner.TOOL_OUTPUT_CHARS


def test_cap_output_keeps_head_and_tail_and_saves_the_full_text(tmp_path, monkeypatch):
    monkeypatch.setattr(aka_eval, "OUTPUT_DIR", tmp_path / "aka-out")
    text = "".join(f"line {i:06d}\n" for i in range(20000))
    shown = aka_eval.cap_output("run", text)
    assert len(shown) <= aka_eval.OUTPUT_CAP
    assert shown.startswith("line 000000\n") and shown.endswith("line 019999\n")
    saved = tmp_path / "aka-out" / "run-1.txt"
    assert f"full output ({len(text)} chars) saved to {saved}" in shown and saved.read_text() == text
    omitted = int(shown.split("[... ")[1].split(" chars omitted")[0])
    note = shown[shown.index("\n[... "):shown.index(" ...]\n") + 6]
    assert len(shown) - len(note) + omitted == len(text)
    aka_eval.cap_output("run", text)
    assert (tmp_path / "aka-out" / "run-2.txt").is_file()
    assert aka_eval.cap_output("run", "short") == "short"


def test_aka_eval_run_maps_solution_to_the_package_root(tmp_path, monkeypatch):
    ws = tmp_path / "workspace"
    for rel, text in {"solution/kernel.py": "K", "solution/helper.py": "H", "solution/__pycache__/x.pyc": "junk",
                      "reference/model.py": "M", "scratch/check.py": "C", "scratch/data/cfg.json": "{}"}.items():
        (ws / rel).parent.mkdir(parents=True, exist_ok=True)
        (ws / rel).write_text(text)
    monkeypatch.setattr(aka_eval, "WORKSPACE", ws)
    monkeypatch.chdir(ws)
    files, problem = aka_eval.run_files(["scratch/check.py", str(ws / "scratch" / "data"), "solution/kernel.py"])
    assert problem is None
    assert files == {"kernel.py": "K", "helper.py": "H", "scratch/check.py": "C", "scratch/data/cfg.json": "{}"}
    assert aka_eval.run_files(["/etc/passwd"])[1] == "/etc/passwd is outside /workspace"
    assert aka_eval.run_files(["scratch/missing.py"])[1] == "scratch/missing.py does not exist"
    sent = {}
    monkeypatch.setattr(aka_eval, "proxy", lambda path, payload, timeout: sent.update(path=path, **payload) or
                        {"ok": True, "text": "run on MI355X: exit 0 in 1.0 s\n--- stdout ---\nok"})
    assert aka_eval.main(["run", "-f", "scratch/check.py", "-t", "900", "--", "python3", "scratch/check.py",
                          "--n", "a b"]) == 0
    assert sent["path"] == "/run" and sent["timeout_s"] == aka_eval.RUN_MAX_TIMEOUT_S
    assert sent["cmd"] == "python3 scratch/check.py --n 'a b'" and "scratch/check.py" in sent["files"]


def test_tool_output_limits_in_claude_env(tmp_path):
    env = cc_runner.claude_env(make_proxy(tmp_path, FakeClient()).spec)
    assert env["BASH_MAX_OUTPUT_LENGTH"] == str(cc_runner.TOOL_OUTPUT_CHARS)
    assert env["CLAUDE_CODE_FILE_READ_MAX_OUTPUT_TOKENS"] == str(cc_runner.READ_MAX_OUTPUT_TOKENS)


def test_cap_output_wrapper_runs_the_command_and_caps_long_output(tmp_path):
    import subprocess  # noqa: PLC0415

    env = {"PATH": "/usr/bin:/bin", "CC_AKA_EVAL": str(HERE.parent / "image" / "aka_eval.py"),
           "CC_WORKSPACE": str(tmp_path)}
    wrapper = [sys.executable, str(HERE.parent / "image" / "cap_output.py")]
    short = subprocess.run(wrapper + ["echo out; echo err >&2; exit 3"], env=env, capture_output=True, text=True)
    assert short.returncode == 3 and short.stdout == "out\nerr\n"
    long = subprocess.run(wrapper + ["seq 1 100000"], env=env, capture_output=True, text=True)
    assert long.returncode == 0 and len(long.stdout) <= aka_eval.OUTPUT_CAP
    assert long.stdout.startswith("1\n2\n") and long.stdout.endswith("99999\n100000\n")
    saved = tmp_path / "aka-out" / "bash-1.txt"
    assert str(saved) in long.stdout and saved.read_text() == "".join(f"{i}\n" for i in range(1, 100001))
    killed = subprocess.run(wrapper + ["kill -9 $$"], env=env, capture_output=True, text=True)
    assert killed.returncode == 137


def test_compaction_env_and_system_prompt(tmp_path):
    spec = make_proxy(tmp_path, FakeClient(), max_turns=-1, max_output_tokens=16384).spec
    assert cc_runner.compaction_env(spec) == {"DISABLE_AUTO_COMPACT": "1"}
    assert "no summarization" in cc_runner.system_append(spec)
    spec.context_tokens, spec.compact_at = 262144, 150000
    env = cc_runner.claude_env(spec)
    assert env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == "262144" and env["CLAUDE_AUTOCOMPACT_PCT_OVERRIDE"] == "61"
    assert "DISABLE_AUTO_COMPACT" not in env and "DISABLE_COMPACT" not in env
    assert cc_runner.compaction_threshold(spec) == 149913
    append = cc_runner.system_append(spec)
    assert "about 149K tokens it is summarized automatically" in append and "no summarization" not in append
    with tarfile.open(fileobj=io.BytesIO(cc_runner.home_tar(spec, "eval-token", "prompt"))) as tar:
        assert json.loads(tar.extractfile(".claude.json").read())["autoCompactEnabled"] is True
        assert json.loads(tar.extractfile(".claude/settings.json").read())["autoCompactEnabled"] is True
