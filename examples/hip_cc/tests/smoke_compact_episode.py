"""Smoke episode: Claude Code auto-compacts through cc-runner and cc-gateway, then keeps working.

The same stack as dry_run_episode.py (runner on the host, gateway and mock session server in the dev image, the
mock grader), on a FlyDSL workspace with ``aka-eval run``, auto-compaction at 150K of a 256K window and the
tool-output cap. The mock session server reports 10K more input tokens per step (``--usage-ramp``), so Claude
Code compacts after about 15 steps; the mock's summary names the ``compact_resumed`` script, which the
continued session follows (one ``aka-eval run``, then the final text).

    python3 smoke_compact_episode.py --image flydsl-cc-rollout:<tag> --workspace <aka13 ws> --task-id <id> \
        --task-version <v> --out <dir>
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from dry_run_episode import DEV_IMAGE, ROOT, SERVED, free_port, http, secret_file, wait_http  # noqa: E402

CONTEXT, COMPACT_AT, RAMP = 262144, 150000, 10000


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--task-version", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--wall-s", type=int, default=900)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    secret_dir = Path(f"/tmp/cc-smoke-{os.getpid()}")
    secret_dir.mkdir(mode=0o700)
    secret_file(secret_dir / "grader_token")
    admin = secret_file(secret_dir / "admin_token")
    runner_token = secret_file(secret_dir / "runner_token")
    grader_port, session_port, gw_port, runner_port = (free_port() for _ in range(4))
    url_file = out / "grader_urls.txt"
    url_file.write_text(f"http://127.0.0.1:{grader_port}\n")
    env = {**os.environ, "HIP_SANDBOX_TOKEN_FILE": str(secret_dir / "grader_token"), "HIP_SF_URL_FILE": str(url_file),
           "CC_TARGET_LANGUAGE": "flydsl", "CC_KERNEL_FILE": "solution/kernel.py"}
    procs, dev = [], f"cc-smoke-dev-{os.getpid()}"
    try:
        procs.append(subprocess.Popen([sys.executable, str(HERE / "mock_grader.py"), "--port", str(grader_port),
                                       "--token-file", str(secret_dir / "grader_token"), "--log",
                                       str(out / "grader.jsonl")],
                                      stdout=open(out / "grader.txt", "w"), stderr=subprocess.STDOUT))
        inner = (f"cd {ROOT} && (python3 tests/mock_anthropic.py --role session --port {session_port} "
                 f"--log {out}/session.jsonl --default-scenario compact --usage-ramp {RAMP} "
                 f"> {out}/session.txt 2>&1 &) && CC_KERNEL_FILE=solution/kernel.py CC_KERNEL_IMPLEMENTED=0 "
                 f"python3 cc_gateway.py --host 127.0.0.1 --port {gw_port} --admin-token-file "
                 f"{secret_dir}/admin_token --log-dir {out}/gw_logs --served-model {SERVED} > {out}/gateway.txt 2>&1")
        subprocess.run(["docker", "run", "-d", "--rm", "--name", dev, "--user", f"{os.getuid()}:{os.getgid()}",
                        "--network", "host", "-e", "HOME=/tmp", "-e", "OMP_NUM_THREADS=1",
                        "-e", f"PYTHONPATH={ROOT.parents[1]}", "-v", "/home/yuankach:/home/yuankach:ro",
                        "-v", f"{out}:{out}", "-v", f"{secret_dir}:{secret_dir}:ro", DEV_IMAGE, "bash", "-c", inner],
                       check=True, stdout=subprocess.DEVNULL)
        procs.append(subprocess.Popen([sys.executable, str(ROOT / "cc_runner.py"), "--host", "127.0.0.1", "--port",
                                       str(runner_port), "--image", args.image, "--capacity", "2", "--token-file",
                                       str(secret_dir / "runner_token"), "--sock-root",
                                       f"/tmp/cc-sock-smoke-{os.getpid()}", "--log-root", str(out / "episodes")],
                                      env=env, stdout=open(out / "runner.txt", "w"), stderr=subprocess.STDOUT))
        wait_http(f"http://127.0.0.1:{grader_port}/healthz")
        wait_http(f"http://127.0.0.1:{gw_port}/healthz")
        episode, token = f"smoke-compact-{int(time.time())}", secret_file(secret_dir / "gw_token")
        http("POST", f"http://127.0.0.1:{gw_port}/episodes", admin, {
            "episode": episode, "token": token, "model": SERVED, "context": CONTEXT, "max_out": 16384,
            "max_calls": -1, "wall_s": args.wall_s, "compact_at": COMPACT_AT, "implemented": False,
            "session_url": f"http://127.0.0.1:{session_port}/sessions/{episode}"})
        time.sleep(1)
        started = time.time()
        print("start:", http("POST", f"http://127.0.0.1:{runner_port}/episodes", runner_token, {
            "episode": episode, "task_id": args.task_id, "task_version": args.task_version,
            "workspace_dir": args.workspace, "gateway_url": f"http://127.0.0.1:{gw_port}", "gateway_token": token,
            "model": SERVED, "wall_s": args.wall_s, "max_turns": -1, "max_output_tokens": 16384,
            "budgets": {"compile": -1, "correctness": -1, "performance": -1, "counters": -1},
            "gpu_run": True, "context_tokens": CONTEXT, "compact_at": COMPACT_AT}), flush=True)
        result = {}
        while time.time() - started < args.wall_s + 300:
            result = http("GET", f"http://127.0.0.1:{runner_port}/episodes/{episode}?wait=60", runner_token,
                          timeout=90)
            if "result" in result:
                break
        gateway = http("DELETE", f"http://127.0.0.1:{gw_port}/episodes/{episode}", admin)
    finally:
        for proc in procs:
            proc.terminate()
        subprocess.run(["docker", "rm", "-f", dev], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for path in secret_dir.iterdir():
            path.unlink()
        secret_dir.rmdir()
    res = result.get("result", {})
    metrics = res.get("metrics", {})
    log_dir = Path(res.get("log_dir", out))
    stream = jsonl(log_dir / "stream.jsonl")
    boundaries = [e for e in stream if e.get("subtype") == "compact_boundary"]
    final = next((e for e in reversed(stream) if e.get("type") == "result"), {})
    session = [r for r in jsonl(out / "session.jsonl") if r.get("path", "").endswith("/v1/messages")]
    rejected = [r for r in session if r.get("miles_verdict", "ok") != "ok"]
    results = []
    for event in stream:
        for block in (event.get("message") or {}).get("content") or [] if event.get("type") == "user" else []:
            if isinstance(block, dict) and block.get("type") == "tool_result":
                inner = block.get("content")
                results.append(inner if isinstance(inner, str) else
                               "\n".join(b.get("text", "") for b in inner or [] if isinstance(b, dict)))
    big = next((t for t in results if "line 000000" in t), "")
    runs = [g for g in jsonl(out / "grader.jsonl") if g.get("path") == "/run" and "cmd" in g]
    compactions = gateway.get("compaction_events") or []
    nudges = [e for e in jsonl(out / "gw_logs" / f"{episode}.jsonl") if e.get("event") == "nudge"]
    verdicts = {
        "finished_after_compaction": final.get("result") == "Resumed after compaction.",
        "one_compact_boundary_near_150k": len(boundaries) == 1
        and 140000 <= boundaries[0]["compact_metadata"]["pre_tokens"] <= 160000,
        "gateway_logged_one_compaction": gateway.get("compactions") == 1 and bool(compactions)
        and compactions[0].get("after_input_est") is not None,
        "compaction_counted_in_calls": gateway.get("calls", 0) >= 18,
        "no_context_stop": gateway.get("stop_reason") is None,
        "no_miles_rejections": not rejected,
        "big_bash_output_capped": 0 < len(big) <= 16000 and "/workspace/aka-out/bash-1.txt" in big
        and "line 003999" in big,
        "run_sent_kernel_at_package_root": len(runs) == 1 and "kernel.py" in runs[0]["files"]
        and "scratch/check.py" in runs[0]["files"] and not any(f.startswith("solution/") for f in runs[0]["files"]),
        "run_counted": metrics.get("checks", {}).get("runs", {}).get("ok") == 1,
        # The workspace is from scratch and the script never writes solution/, so the final end_turn is nudged;
        # the compaction reply never is.
        "compaction_reply_not_nudged": bool(compactions) and all(
            e.get("call") != compactions[0]["call"] for e in nudges),
    }
    report = {"episode": episode, "wall_s": round(time.time() - started, 1), "verdicts": verdicts,
              "compact_boundaries": [b["compact_metadata"] for b in boundaries], "gateway": gateway,
              "metrics": metrics, "big_result_chars": len(big), "big_result_tail": big[-400:], "runs": runs,
              "log_dir": str(log_dir)}
    (out / "smoke-report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    ok = all(verdicts.values())
    print("SMOKE:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
