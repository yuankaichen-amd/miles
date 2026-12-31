"""FlyDSL RL harness (flydsl-rl-from-base-plan.md B.3-B.8): the final submit round in the gateway and the runner,
``aka-eval submit``, last-kernel reward with a log-only best grade, the reward terms, the gated call bonus, the clock
ratchet and the concurrency gate. No network, no docker.

    PYTHONPATH=<miles> python3 -m pytest -q examples/hip_cc/tests/test_flydsl_rl.py
"""

from __future__ import annotations

import asyncio
import json
import math
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import cc_gateway  # noqa: E402
import cc_runner  # noqa: E402
import hip_cc_agent  # noqa: E402
import hip_cc_reward as rw  # noqa: E402
from hip_cc_schedule import ConcurrencyGate, Schedule, pool_utilization  # noqa: E402
from hip_grader_client import Result  # noqa: E402
from test_cc_gateway import Harness, events_of, result_for, simple_body, tool  # noqa: E402
from test_cc_runner import GOOD, FakeClient, aka_eval, make_proxy  # noqa: E402
from test_hip_cc_agent import GRADE_OK, LABEL, RUNNER_OK, FakeCluster, make_agent  # noqa: E402


def run(coro):
    return asyncio.run(coro)


def last_note(h):
    content = h.mock.received[-1]["body"]["messages"][-1]["content"]
    block = content[-1]
    return block.get("text") if block.get("type") == "text" else str(block.get("content"))


# ---------------------------------------------------------------- gateway: final round


def test_final_round_starts_at_the_call_cap_and_ends_after_its_calls(tmp_path):
    async def go():
        h = Harness(tmp_path)
        episode, token = await h.register(max_calls=2, final_calls=2, final_s=180, reasoning_cap=0)
        body = simple_body("task")
        messages = list(body["messages"])
        for i in range(5):
            block = tool("Bash", {"command": f"echo {i}"})
            messages += [{"role": "assistant", "content": [block]}, result_for(block, f"out{i}")]
            await h.call(episode, token, {**body, "messages": messages})
        assert len(h.mock.received) == 4
        notes = [m["body"]["messages"][-1]["content"][-1]["content"] for m in h.mock.received[2:]]
        assert "Budget reached. Submit your best kernel." in notes[0] and "aka-eval submit" in notes[0]
        assert "Final round:" in notes[1] and "Budget reached" not in notes[1]
        # the trigger turn keeps its note in later requests: one consistent history
        assert h.mock.received[3]["body"]["messages"][-3]["content"][-1]["content"] == notes[0]
        summary = await h.finish(episode)
        assert summary["stop_reason"] == "final_round_done"
        assert summary["final_round"]["trigger"] == "max_calls" and summary["final_round"]["calls"] == 2
        assert any(e["event"] == "final_round" for e in events_of(h, episode))

    run(go())


def test_final_round_starts_with_the_time_reserve_left(tmp_path):
    async def go():
        h = Harness(tmp_path)
        episode, token = await h.register(wall_s=1000, final_calls=6, final_s=180, reasoning_cap=0)
        await h.call(episode, token, simple_body("a"))
        assert h.gateway.episodes[episode].final_at is None
        h.gateway.episodes[episode].created -= 830
        block = tool("Bash", {"command": "ls"})
        await h.call(episode, token, {**simple_body("a"), "messages": simple_body("a")["messages"] + [
            {"role": "assistant", "content": [block]}, result_for(block)]})
        assert "Budget reached" in last_note(h)
        assert h.gateway.episodes[episode].final_trigger == "wall_clock"
        # the round has its own 180 s; past it the episode stops
        h.gateway.episodes[episode].final_at -= 181
        r = await h.call(episode, token, simple_body("b"))
        assert r.headers.get("x-cc-gateway-synthetic") == "1"
        assert (await h.finish(episode))["stop_reason"] == "final_round_done"

    run(go())


def test_final_round_starts_before_the_context_stop_and_caps_output(tmp_path):
    async def go():
        h = Harness(tmp_path)
        episode, token = await h.register(context=8000, stop_margin=500, final_reserve=3000, final_out=700,
                                          final_calls=6, max_out=4000, reasoning_cap=0)
        await h.call(episode, token, simple_body("x" * 3000))
        assert h.gateway.episodes[episode].final_at is None
        await h.call(episode, token, simple_body("x" * 14000))
        ep = h.gateway.episodes[episode]
        assert ep.final_trigger == "context" and "Budget reached" in last_note(h)
        assert h.mock.received[-1]["body"]["max_tokens"] <= 700
        ep.final_output_tokens = 700
        r = await h.call(episode, token, simple_body("x" * 14000))
        assert r.headers.get("x-cc-gateway-synthetic") == "1"
        assert (await h.finish(episode))["stop_reason"] == "final_round_done"

    run(go())


def test_without_final_round_the_old_stops_hold(tmp_path):
    async def go():
        h = Harness(tmp_path)
        episode, token = await h.register(max_calls=1)
        await h.call(episode, token, simple_body())
        await h.call(episode, token, simple_body())
        assert len(h.mock.received) == 1
        assert (await h.finish(episode))["stop_reason"] == "max_calls"

    run(go())


def test_degenerate_replies_are_detected():
    assert cc_gateway._degenerate("the same line again\n" * 2000)
    prose = " ".join(f"step {i}: load tile {i * 7 % 13} then mfma acc{i % 4} += a{i % 3} * b{i % 5}"
                     for i in range(400))
    assert not cc_gateway._degenerate(prose)
    assert not cc_gateway._degenerate("x" * 100)


# ---------------------------------------------------------------- runner: final round and submit


def test_final_round_allows_one_correctness_and_nothing_else(tmp_path):
    client = FakeClient()
    state = {"active": False}
    proxy = make_proxy(tmp_path, client, {"final_probe": lambda: state["active"]}, final_s=180, final_checks=1,
                       budgets={"correctness": 1, "performance": 4}, gpu_run=True)
    assert run(proxy.check("correctness", GOOD + " 0"))[0]
    assert "budget exhausted" in run(proxy.check("correctness", GOOD + " 1"))[1]
    state["active"] = True
    proxy.final_checked_at = 0
    ok, text = run(proxy.check("performance", GOOD + " 2"))
    assert not ok and "not available in the final round" in text
    ok, text = run(proxy.check("correctness", GOOD + " 2"))
    assert ok and "correctness check" in text and proxy.final_used == 1
    ok, text = run(proxy.check("correctness", GOOD + " 3"))
    assert not ok and "used up" in text
    # the same code again is the cached verdict, not a new check
    assert run(proxy.check("correctness", GOOD + " 2"))[0]
    ok, text = run(proxy.run_on_gpu({"kernel.py": "x"}, "python3 kernel.py", 10))
    assert not ok and "final round" in text
    assert proxy.metrics()["final_round"]["seen"] is True


def test_submit_route_records_and_checks(tmp_path):
    client = FakeClient()
    proxy = make_proxy(tmp_path, client, {"final_probe": lambda: True}, final_s=180)

    class Req:
        method, path = "POST", "/submit"

        def __init__(self, body):
            self.body = body

        def bearer(self):
            return proxy.token

        def json(self):
            return self.body

    reply = json.loads(run(proxy.handle(Req({"code": GOOD, "source": "scratch/best.py"}))).split(b"\r\n\r\n", 1)[1])
    assert reply["ok"] and "submitted scratch/best.py" in reply["text"]
    assert proxy.submitted["final"] is True and proxy.final_used == 1


def test_aka_eval_submit_places_a_file_or_a_directory(tmp_path, monkeypatch):
    ws = tmp_path / "workspace"
    (ws / "solution").mkdir(parents=True)
    (ws / "solution" / "kernel.py").write_text("old")
    (ws / "solution" / "helper.py").write_text("old helper")
    (ws / "scratch" / "v2").mkdir(parents=True)
    (ws / "scratch" / "best.py").write_text("best")
    (ws / "scratch" / "v2" / "kernel.py").write_text("v2")
    (ws / "scratch" / "v2" / "tiles.py").write_text("tiles")
    monkeypatch.setattr(aka_eval, "WORKSPACE", ws)
    monkeypatch.setattr(aka_eval, "SOURCE", ws / "solution" / "kernel.py")
    monkeypatch.chdir(ws)
    assert aka_eval.place_submission("scratch/best.py") is None
    assert (ws / "solution" / "kernel.py").read_text() == "best"
    assert aka_eval.place_submission("scratch/v2") is None
    assert sorted(p.name for p in (ws / "solution").iterdir()) == ["kernel.py", "tiles.py"]
    assert "outside" in aka_eval.place_submission("/etc/passwd")
    assert "has no kernel.py" in aka_eval.place_submission("scratch")


def test_runner_extends_the_container_timeout_by_the_final_round(tmp_path):
    proxy = make_proxy(tmp_path, FakeClient(), final_s=180, wall_s=1000)
    tar = cc_runner.home_tar(proxy.spec, "t", "prompt")
    import io
    import tarfile
    with tarfile.open(fileobj=io.BytesIO(tar)) as f:
        script = f.extractfile(".cc/run.sh").read().decode()
    assert "timeout -s TERM -k 15 1180 claude" in script
    assert "final round" in cc_runner.system_append(proxy.spec)


# ---------------------------------------------------------------- reward terms


def test_task_reward_shape():
    assert rw.task_reward(False, 5.0, "A", 4.0) == 0.0
    assert rw.task_reward(True, 0.1, "A", 4.0) == pytest.approx(0.25)
    assert rw.task_reward(True, 4.0, "A", 4.0) == pytest.approx(1.0)
    assert rw.task_reward(True, 40.0, "A", 4.0) == pytest.approx(1.0)
    mid = math.exp((math.log(0.1) + math.log(4.0)) / 2)
    assert rw.task_reward(True, mid, "A", 4.0) == pytest.approx(0.25 + 0.75 * 0.5)
    assert rw.task_reward(True, 1.0, "B", 2.0) == 0.0
    assert rw.task_reward(True, math.sqrt(2), "B", 2.0) == pytest.approx(0.5)
    assert rw.pipeline_of({"implemented": True}) == "B" and rw.pipeline_of({}) == "A"
    assert rw.pipeline_of({"pipeline": "b"}) == "B"


def test_penalties():
    ok = {"compiled": True, "correct": True, "audit": True}
    assert rw.penalties(ok, "code", {}) == (0.0, [])
    assert rw.penalties(ok, "code", {"cap_hits": 2}) == (pytest.approx(0.04), [])
    assert rw.penalties(ok, "code", {"cap_hits": 9})[0] == pytest.approx(0.1)
    assert rw.penalties({**ok, "audit": False}, "c", {})[1] == ["anti_cheat"]
    assert rw.penalties(ok, "x" * (4 * 1024 * 1024 + 1), {})[1] == ["bundle_size"]
    assert rw.penalties(ok, "c", {"degenerate": 1, "cap_hits": 1})[0] == pytest.approx(0.22)
    assert rw.penalties({**ok, "error": "HIP graph capture failed"}, "c", {})[1] == ["graph_capture"]
    # a kernel that did not compile is not an anti-cheat reject
    assert rw.penalties({"compiled": False, "audit": False}, "c", {})[1] == []


def test_call_bonus_is_gated_to_the_group_best():
    entries = [{"reward": 0.9, "r_task": 0.9, "calls": 50}, {"reward": 0.88, "r_task": 0.88, "calls": 150},
               {"reward": 0.5, "r_task": 0.5, "calls": 10}, {"reward": 0.0, "r_task": 0.0, "calls": 5}]
    out = rw.add_call_bonus(entries, 0.05)
    assert out[0] == pytest.approx(0.9 + 0.05 * 0.75) and out[1] == pytest.approx(0.88 + 0.05 * 0.25)
    assert out[2] == 0.5 and out[3] == 0.0
    # no bonus for a group where nothing worked: giving up early must not pay
    zeros = [{"reward": 0.0, "r_task": 0.0, "calls": c} for c in (5, 100)]
    assert rw.add_call_bonus(zeros, 0.05) == [0.0, 0.0]
    assert rw.add_call_bonus(entries, 0.0) == [e["reward"] for e in entries]
    assert rw.call_bonus(0.05, 400) == 0.0


# ---------------------------------------------------------------- agent: last-kernel reward


LOG_LABEL = {**LABEL, "pipeline": "A", "s_task": 4.0}


def test_last_kernel_is_rewarded_and_best_only_logged(tmp_path):
    cluster = FakeCluster({**RUNNER_OK, "best_code": "// best"})
    last = {**GRADE_OK, "speedup": 1.0, "score": 0.0}
    better = {**GRADE_OK, "speedup": 3.0, "score": 0.65}
    agent, grader = make_agent(tmp_path, cluster, [Result("ok", 200, last), Result("ok", 200, better)])
    agent.config.track_best, agent.config.reward_kernel, agent.config.reward = True, "last", "log"
    out = run(agent.run("http://ss/sessions/a", LOG_LABEL))
    expected = rw.task_reward(True, 1.0, "A", 4.0)
    assert out["hip_cc_graded"] == "final" and out["reward"] == pytest.approx(expected, abs=1e-5)
    assert out["hip_cc_best_r_task"] == pytest.approx(rw.task_reward(True, 3.0, "A", 4.0), abs=1e-5)
    assert out["hip_cc_gap"] > 0
    record = json.loads((tmp_path / "episodes.jsonl").read_text())
    assert record["grade_best"]["score"] == 0.65 and record["reward_terms"]["legacy_score"] == 0.0


# ---------------------------------------------------------------- hybrid roofline reward

# b = 10 us; E = 1 us (room log 10), L = 0.5 us.
ROOF = {"case_0000": {"estimate_us": 1.0, "bound_us": 0.5}}


def times_at(s, b_ms=0.01):
    return {"case_0000": (b_ms, b_ms / s)}


def test_roofline_progress_matches_aka():
    assert rw.roofline_progress(times_at(1.0), ROOF) == 0.0
    assert rw.roofline_progress(times_at(1.019), ROOF) == 0.0
    assert rw.roofline_progress(times_at(10.0), ROOF) == pytest.approx(1 - math.log(1.02) / math.log(10))
    # Past E up to L: at_bound = log(b / L) / room = log 20 / log 10.
    assert rw.roofline_progress(times_at(1000.0), ROOF) == pytest.approx(math.log(20) / math.log(10))
    assert rw.roofline_progress(times_at(1e-6), ROOF) == -1.0
    # Room is at least log 1.3 when the baseline is already near E.
    near = {"case_0000": {"estimate_us": 9.0, "bound_us": 5.0}}
    assert rw.roofline_progress(times_at(1.3 * 1.02), near) == pytest.approx(1.0)
    assert rw.roofline_progress(times_at(2.0), {"other": ROOF["case_0000"]}) is None
    two = {"a": ROOF["case_0000"], "b": ROOF["case_0000"]}
    p = rw.roofline_progress({"a": (0.01, 0.001), "b": (0.01, 0.01)}, two)
    assert p == pytest.approx((1 - math.log(1.02) / math.log(10)) / 2)


def test_roofline_progress_caps_each_case_at_two():
    # b = 10 us, E = 1 us, L = 0.001 us: AKA's ceiling is log(b / L) / room = 4, training clips each case at 2.
    deep = {"case_0000": {"estimate_us": 1.0, "bound_us": 0.001}}
    assert rw.roofline_progress(times_at(1e5), deep, case_cap=None) == pytest.approx(4.0)
    assert rw.roofline_progress(times_at(1e5), deep) == pytest.approx(2.0)
    assert rw.roofline_progress(times_at(10.0), deep) == pytest.approx(1 - math.log(1.02) / math.log(10))
    mixed = {"a": deep["case_0000"], "b": ROOF["case_0000"]}
    p = rw.roofline_progress({"a": (0.01, 1e-7), "b": (0.01, 1e-7)}, mixed)
    assert p == pytest.approx((2.0 + math.log(20) / math.log(10)) / 2)
    top = rw.hybrid_task_reward(True, 1e5, rw.roofline_progress(times_at(1e5), deep))
    assert top == pytest.approx(0.20 + 0.10 + 0.70 * 2.0)


def test_hybrid_task_reward_shape():
    assert rw.hybrid_task_reward(False, 10.0, 1.0) == 0.0
    assert rw.hybrid_task_reward(True, 0.1, -0.5) == pytest.approx(0.20)
    assert rw.hybrid_task_reward(True, 1.0, 0.0) == pytest.approx(0.30)
    assert rw.hybrid_task_reward(True, math.sqrt(0.1), 0.0) == pytest.approx(0.25)
    assert rw.hybrid_task_reward(True, 10.0, 0.5) == pytest.approx(0.65)
    assert rw.hybrid_task_reward(True, 100.0, 1.6) == pytest.approx(0.30 + 0.70 * 1.6)
    assert rw.catch_up(None) == 0.0 and rw.catch_up(5.0) == 1.0
    assert rw.hybrid_log_slope(times_at(3.0), ROOF) == pytest.approx(0.7 / math.log(10), abs=1e-4)
    # Past E the slope stays until the bound clip, then drops to 0.
    assert rw.hybrid_log_slope(times_at(15.0), ROOF) == pytest.approx(0.7 / math.log(10), abs=1e-4)
    assert rw.hybrid_log_slope(times_at(1000.0), ROOF) == 0.0
    assert rw.hybrid_log_slope(times_at(0.5), ROOF) == pytest.approx(0.1 / math.log(10), abs=1e-4)


def test_usable_roofline_falls_back():
    assert rw.usable_roofline({"roofline": {"cases": ROOF}}) == ROOF
    assert rw.usable_roofline({"roofline": ROOF}) == ROOF
    assert rw.usable_roofline({}) is None
    assert rw.usable_roofline({"roofline": {"cases": ROOF}, "roofline_fallback": True}) is None
    assert rw.usable_roofline({"roofline": {"cases": {"case_0000": {"estimate_us": 0, "bound_us": 1}}}}) is None


def graded(s, correct=True, b_ms=0.01):
    per_case = [{"case": "case_0000", "baseline_ms": b_ms, "candidate_ms": b_ms / s, "speedup": s}] if correct else []
    return {**GRADE_OK, "correct": correct, "speedup": s if correct else None, "score": 0.0, "per_case": per_case}


HYB_LABEL = {**LOG_LABEL, "roofline": {"cases": ROOF}}


def hybrid_agent(tmp_path, replies, best_code="// best"):
    cluster = FakeCluster({**RUNNER_OK, "best_code": best_code} if best_code else RUNNER_OK)
    agent, _ = make_agent(tmp_path, cluster, [Result("ok", 200, r) for r in replies])
    agent.config.track_best, agent.config.reward_kernel, agent.config.reward = True, "best_of", "hybrid"
    return agent


def test_hybrid_rewards_the_better_kernel(tmp_path):
    agent = hybrid_agent(tmp_path, [graded(1.0), graded(10.0)])
    out = run(agent.run("http://ss/sessions/a", HYB_LABEL))
    p = rw.roofline_progress(times_at(10.0), ROOF)
    assert out["hip_cc_graded"] == "best"
    assert out["reward"] == pytest.approx(rw.hybrid_task_reward(True, 10.0, p), abs=1e-5)
    record = json.loads((tmp_path / "episodes.jsonl").read_text())
    terms = record["reward_terms"]
    assert terms["formula"] == "hybrid" and terms["factor"] == 1.0 and terms["progress"] == pytest.approx(p, abs=1e-5)


def test_hybrid_keeps_the_final_kernel_when_it_is_better(tmp_path):
    agent = hybrid_agent(tmp_path, [graded(3.0), graded(1.5)])
    out = run(agent.run("http://ss/sessions/a", HYB_LABEL))
    assert out["hip_cc_graded"] == "final"
    p = rw.roofline_progress(times_at(3.0), ROOF)
    assert out["reward"] == pytest.approx(rw.hybrid_task_reward(True, 3.0, p), abs=1e-5)


def test_hybrid_halves_a_correct_best_when_the_final_kernel_is_wrong(tmp_path):
    agent = hybrid_agent(tmp_path, [graded(None, correct=False), graded(1.0)])
    out = run(agent.run("http://ss/sessions/a", HYB_LABEL))
    assert out["hip_cc_graded"] == "best" and out["reward"] == pytest.approx(0.5 * 0.30, abs=1e-5)
    terms = json.loads((tmp_path / "episodes.jsonl").read_text())["reward_terms"]
    assert terms["factor"] == 0.5 and terms["formula"] == "hybrid"


def test_hybrid_wrong_final_and_no_best_scores_zero(tmp_path):
    agent = hybrid_agent(tmp_path, [graded(None, correct=False)], best_code=None)
    out = run(agent.run("http://ss/sessions/a", HYB_LABEL))
    assert out["reward"] == 0.0 and out["hip_cc_graded"] == "final"


def test_hybrid_falls_back_to_the_log_reward_without_a_roofline(tmp_path):
    for label in (LOG_LABEL, {**HYB_LABEL, "roofline_fallback": True}):
        agent = hybrid_agent(tmp_path, [graded(None, correct=False), graded(2.0)])
        out = run(agent.run("http://ss/sessions/a", label))
        assert out["reward"] == pytest.approx(0.5 * rw.task_reward(True, 2.0, "A", 4.0), abs=1e-5)
        terms = json.loads((tmp_path / "episodes.jsonl").read_text().splitlines()[-1])["reward_terms"]
        assert terms["formula"] == "log"


def test_final_round_and_clock_reach_the_gateway_and_runner(tmp_path):
    cluster = FakeCluster(RUNNER_OK)
    agent, _ = make_agent(tmp_path, cluster, [Result("ok", 200, GRADE_OK)])
    agent.config.final_calls, agent.config.reward = 6, "log"
    agent.schedule = Schedule(str(tmp_path / "schedule.json"), t0=3000)
    run(agent.run("http://ss/sessions/a", LOG_LABEL))
    assert cluster.registered["final_calls"] == 6 and cluster.registered["wall_s"] == 3000.0
    assert cluster.spec["final_s"] == 180 and cluster.spec["wall_s"] == 3000
    run(agent.run("http://ss/sessions/a", {**LOG_LABEL, "wall_s": 3600, "context": 262144}))
    assert cluster.registered["wall_s"] == 3600.0 and cluster.registered["context"] == 262144


def test_step_terms():
    metas = [{"hip_cc_r_task": 0.5, "hip_cc_best_r_task": 0.75, "hip_cc_gap": 0.25, "hip_cc_calls": 10,
              "hip_cc_cap_hits": 1, "hip_cc_final_trigger": "wall_clock", "hip_cc_correct": False,
              "hip_cc_submitted": True},
             {"hip_cc_r_task": 1.0, "hip_cc_best_r_task": 1.0, "hip_cc_gap": 0.0, "hip_cc_calls": 30,
              "hip_cc_cap_hits": 0, "hip_cc_final_trigger": None, "hip_cc_correct": True}]
    out = hip_cc_agent._step_terms(metas)
    assert out["r_task_mean"] == 0.75 and out["gap_mean"] == 0.125 and out["clock_stop_rate"] == 0.5
    assert out["cap_hits_per_call"] == 0.025 and out["forced_submitted"] == 1.0
    assert out["forced_lost_correct"] == 1.0


# ---------------------------------------------------------------- schedule


def test_clock_ratchet_moves_only_while_the_gate_is_open(tmp_path):
    path = tmp_path / "s.json"
    s = Schedule(str(path), t0=3600, t_min=1800, rate=0.005)
    assert s.on_step(0, 0.1) == 3600            # no evaluation yet: gate closed
    s.on_eval(0, 0.50)
    assert s.on_step(1, 0.1) == pytest.approx(3582)
    assert s.on_step(1, 0.1) == pytest.approx(3582)   # replaying a step changes nothing
    s.on_eval(10, 0.47)                          # 0.47 < 0.97 * 0.50
    assert s.on_step(2, 0.1) == pytest.approx(3582)
    s.on_eval(20, 0.49)                          # within 0.97 of the trailing-20 best (0.50 at step 0 is out)
    assert s.on_step(3, 0.1) == pytest.approx(3582 * 0.995)
    assert s.on_step(4, 0.2) == pytest.approx(3582 * 0.995)   # clock-stop rate above 1.5x step 0's
    reloaded = Schedule(str(path))
    assert reloaded.clock_s() == pytest.approx(3582 * 0.995) and reloaded.state["step"] == 4
    floor = Schedule(None, t0=1801, t_min=1800)
    floor.on_eval(0, 1.0)
    assert floor.on_step(0, None) == 1800 and floor.on_step(1, None) == 1800


def test_bonus_lambda_ramps():
    s = Schedule(None, lam=0.05, lam_steps=50)
    assert s.lam(0) == 0 and s.lam(25) == pytest.approx(0.025) and s.lam(80) == 0.05


def test_pool_utilization_reads_both_health_formats():
    route = {"ok": True, "executors": [{"workers": 8, "healthy": 8, "idle": 2}, {"workers": 8, "healthy": 8,
                                                                                   "idle": 6}]}
    assert pool_utilization(route) == (16, 0.5)
    assert pool_utilization({"healthy": 30}) == (30, None)


def test_concurrency_gate_lowers_to_the_floor_and_recovers():
    clock = [0.0]
    gate = ConcurrencyGate(start=96, floor=64, step=8, high=0.75, low=0.6, window_s=3600, hold_s=1800,
                           clock=lambda: clock[0])
    for _ in range(200):
        clock[0] += 60
        gate.observe(0.9)
    assert gate.limit == 64
    for _ in range(400):
        clock[0] += 60
        gate.observe(0.3)
    assert gate.limit == 96

    async def go():
        g = ConcurrencyGate(start=2, floor=1, clock=lambda: 0.0)
        await g.acquire()
        await g.acquire()
        waiter = asyncio.create_task(g.acquire())
        await asyncio.sleep(0.01)
        assert not waiter.done()
        await g.release()
        await asyncio.wait_for(waiter, 1)
        assert g.active == 2

    run(go())


# ---------------------------------------------------------------- sampling filter (miles stubbed)


@pytest.fixture
def sampling(monkeypatch):
    base = types.ModuleType("miles.rollout.data_source")

    class RolloutDataSource:
        pass

    class RolloutDataSourceWithBuffer(RolloutDataSource):
        pass

    base.RolloutDataSource, base.RolloutDataSourceWithBuffer = RolloutDataSource, RolloutDataSourceWithBuffer
    types_mod = types.ModuleType("miles.rollout.filter_hub.base_types")

    class FilterOutput:
        def __init__(self, keep, reason=None):
            self.keep, self.reason = keep, reason

    types_mod.FilterOutput = FilterOutput
    for name in ("miles.rollout", "miles.rollout.filter_hub"):
        package = types.ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)
    monkeypatch.setitem(sys.modules, "miles.rollout.data_source", base)
    monkeypatch.setitem(sys.modules, "miles.rollout.filter_hub.base_types", types_mod)
    sys.modules.pop("hip_cc_sampling", None)
    import hip_cc_sampling  # noqa: PLC0415

    yield hip_cc_sampling
    sys.modules.pop("hip_cc_sampling", None)


class S:
    def __init__(self, reward, r_task, calls, slope=0.1):
        self.reward, self.label = reward, {"task_id": "flydsl/x"}
        self.metadata = {"hip_cc_r_task": r_task, "hip_cc_calls": calls, "hip_cc_slope": slope}

    def get_reward_value(self, args):
        return self.reward


def test_filter_adds_the_bonus_to_every_sample_once(tmp_path, monkeypatch, sampling):
    schedule = tmp_path / "s.json"
    schedule.write_text(json.dumps({"step": 59}))
    monkeypatch.setenv("CC_SCHEDULE_FILE", str(schedule))
    monkeypatch.setenv("CC_REWARD", "log")
    monkeypatch.setenv("CC_TASK_STATS", str(tmp_path / "stats.jsonl"))
    sampling._SCHEDULE = None
    episode_a = [S(0.9, 0.9, 40), S(0.9, 0.9, 40)]
    group = [episode_a, [S(0.3, 0.3, 10)], [S(0.0, 0.0, 5)]]
    out = sampling.keep_informative_group(SimpleNamespace(), group)
    assert out.keep
    assert [s.reward for s in episode_a] == [pytest.approx(0.9 + 0.05 * 0.8)] * 2
    assert group[1][0].reward == 0.3 and group[2][0].reward == 0.0
    sampling.keep_informative_group(SimpleNamespace(), group)
    assert episode_a[0].reward == pytest.approx(0.9 + 0.05 * 0.8)
    stats = [json.loads(line) for line in (tmp_path / "stats.jsonl").read_text().splitlines()]
    assert stats[0]["lambda"] == 0.05


def test_hybrid_reward_adds_the_bonus_too(tmp_path, monkeypatch, sampling):
    schedule = tmp_path / "s.json"
    schedule.write_text(json.dumps({"step": 59}))
    monkeypatch.setenv("CC_SCHEDULE_FILE", str(schedule))
    monkeypatch.setenv("CC_REWARD", "hybrid")
    monkeypatch.setenv("CC_TASK_STATS", str(tmp_path / "stats.jsonl"))
    sampling._SCHEDULE = None
    group = [[S(0.9, 0.9, 40)], [S(0.3, 0.3, 10)], [S(0.0, 0.0, 5)]]
    sampling.keep_informative_group(SimpleNamespace(), group)
    assert group[0][0].reward == pytest.approx(0.9 + 0.05 * 0.8)


def test_log_reward_noise_filter_uses_the_slopes(sampling):
    near = [0.700, 0.702, 0.699, 0.701]
    assert sampling.judge_slopes(near, [0.2] * 4, 1.5, 0.031)[:2] == (False, "noise_std")
    assert sampling.judge_slopes([0.25, 0.9, 0.0, 0.6], [0.2] * 4, 1.5, 0.031)[0]
    assert sampling.judge_slopes([0.25] * 4, [0.0] * 4, 1.5, 0.031)[1] == "zero_std_0.2"
