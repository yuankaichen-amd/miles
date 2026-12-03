"""Measure where Claude Code auto-compacts, and how it cuts large Bash and Read output, against the scripted mock.

Runs ``claude -p`` (SCENARIO:compact) once per environment variant. The mock reports ``--usage-ramp`` more input
tokens per step, so the request that carries the compaction prompt shows the trigger to within one ramp step.

    python3 probe_compact.py --claude <claude.exe> --out <dir> [--ramp 10000]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from capture_cc_sessions import SERVED, free_port, start, wait_http  # noqa: E402

BASE = {"ANTHROPIC_MODEL": SERVED, "ANTHROPIC_SMALL_FAST_MODEL": "bg-stub", "ANTHROPIC_DEFAULT_HAIKU_MODEL": "bg-stub",
        "CLAUDE_CODE_MAX_OUTPUT_TOKENS": "16384", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "DISABLE_TELEMETRY": "1", "DISABLE_ERROR_REPORTING": "1", "DISABLE_AUTOUPDATER": "1",
        "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost",
        "BASH_MAX_OUTPUT_LENGTH": "16000", "CLAUDE_CODE_FILE_READ_MAX_OUTPUT_TOKENS": "4000"}
VARIANTS = {
    "default": {},
    "max_ctx": {"CLAUDE_CODE_MAX_CONTEXT_TOKENS": "262144"},
    "max_ctx+window180k": {"CLAUDE_CODE_MAX_CONTEXT_TOKENS": "262144", "CLAUDE_CODE_AUTO_COMPACT_WINDOW": "180000"},
    "max_ctx+pct60": {"CLAUDE_CODE_MAX_CONTEXT_TOKENS": "262144", "CLAUDE_AUTOCOMPACT_PCT_OVERRIDE": "60"},
    "max_ctx+window170k": {"CLAUDE_CODE_MAX_CONTEXT_TOKENS": "262144", "CLAUDE_CODE_AUTO_COMPACT_WINDOW": "170000"},
    "max_ctx+pct61": {"CLAUDE_CODE_MAX_CONTEXT_TOKENS": "262144", "CLAUDE_AUTOCOMPACT_PCT_OVERRIDE": "61"},
    "prefix": {"CLAUDE_CODE_SHELL_PREFIX": "{home}/prefix.sh"},
}
PREFIX_SH = """#!/bin/bash
python3 -c 'import json, sys; open(sys.argv[1], "a").write(json.dumps(sys.argv[2:]) + "\\n")' "$HOME/prefix.log" "$@"
exec "$@"
"""


def tool_results(body: dict) -> list[str]:
    out = []
    for message in body.get("messages", []):
        for block in message.get("content") if isinstance(message.get("content"), list) else []:
            if block.get("type") == "tool_result":
                inner = block.get("content")
                out.append(inner if isinstance(inner, str) else
                           "\n".join(b.get("text", "") for b in inner or [] if isinstance(b, dict)))
    return out


def probe(args, name: str, extra: dict, out: Path) -> dict:
    port = free_port()
    log = out / f"{name}.requests.jsonl"
    log.unlink(missing_ok=True)
    mock = start([sys.executable, str(HERE / "mock_anthropic.py"), "--role", "session", "--port", str(port),
                  "--log", str(log), "--no-validate", "--usage-ramp", str(args.ramp)], out / f"{name}.mock.txt")
    try:
        wait_http(f"http://127.0.0.1:{port}/health")
        with tempfile.TemporaryDirectory() as tmp:
            home, work = Path(tmp, "home"), Path(tmp, "work")
            (home / ".claude").mkdir(parents=True), work.mkdir()
            (home / ".claude.json").write_text(json.dumps({"autoCompactEnabled": True, "hasCompletedOnboarding": True}))
            (home / ".claude" / "settings.json").write_text(json.dumps({"autoCompactEnabled": True}))
            (home / "prefix.sh").write_text(PREFIX_SH)
            (home / "prefix.sh").chmod(0o755)
            extra = {k: v.format(home=home) for k, v in extra.items()}
            env = {"PATH": "/usr/bin:/bin", "HOME": str(home), "ANTHROPIC_BASE_URL": f"http://127.0.0.1:{port}",
                   "ANTHROPIC_API_KEY": "mock-key-not-a-secret", **BASE, **extra}
            started = time.time()
            proc = subprocess.run([args.claude, "-p", f"SCENARIO:{args.scenario} Follow the scripted steps.", "--model", SERVED,
                                   "--output-format", "stream-json", "--verbose", "--dangerously-skip-permissions",
                                   "--no-session-persistence"],
                                  cwd=work, env=env, capture_output=True, text=True, timeout=args.timeout)
            prefix_log = (home / "prefix.log").read_text() if (home / "prefix.log").exists() else ""
            persisted = sorted(str(p.relative_to(tmp)) for p in Path(tmp).rglob("*")
                               if p.is_file() and "tool-results" in str(p))
    finally:
        mock.terminate()
        mock.wait()
    (out / f"{name}.stream.jsonl").write_text(proc.stdout)
    (out / f"{name}.stderr.txt").write_text(proc.stderr)
    served = [r for r in map(json.loads, log.read_text().splitlines())
              if r.get("path") == "/v1/messages" and (r.get("body") or {}).get("model") == SERVED]
    rows, previous = [], 0
    for index, record in enumerate(served):
        body = record["body"]
        users = [m for m in body["messages"] if m.get("role") == "user"]
        last = json.dumps(users[-1].get("content")) if users else ""
        compaction = "Your task is to create a detailed summary of the conversation so far" in last
        assistants = sum(1 for m in body["messages"] if m.get("role") == "assistant")
        rows.append({"i": index, "assistants": assistants, "prev_reported_input": previous, "compaction": compaction,
                     "has_tools": bool(body.get("tools")), "max_tokens": body.get("max_tokens"),
                     "first_user_head": json.dumps(users[0].get("content"))[:160] if users else ""})
        previous = args.ramp * (assistants + 1) if not compaction else 0
    results = tool_results(served[-1]["body"]) if served else []
    by_step = {}
    for record in served:
        found = tool_results(record["body"])
        for k, text in enumerate(found[:3]):
            by_step.setdefault(k, text)
    events = [json.loads(line) for line in proc.stdout.splitlines() if line.startswith("{")]
    final = next((e for e in reversed(events) if e.get("type") == "result"), {})
    return {"variant": name, "env": extra, "exit": proc.returncode, "elapsed_s": round(time.time() - started, 1),
            "result": str(final.get("result", ""))[:200], "requests": rows,
            "compaction_at_prev_input": [r["prev_reported_input"] for r in rows if r["compaction"]],
            "compact_boundaries": [e for e in events if e.get("subtype") == "compact_boundary"],
            "bash_big_result": {"chars": len(by_step.get(0, "")), "head": by_step.get(0, "")[:300],
                                "tail": by_step.get(0, "")[-600:]},
            "read_big_result": {"chars": len(by_step.get(2, "")), "head": by_step.get(2, "")[:300],
                                "tail": by_step.get(2, "")[-400:]},
            "persisted_files": persisted, "prefix_log": prefix_log[:4000],
            "all_results": [{"chars": len(t), "head": t[:240], "tail": t[-240:]}
                            for t in (tool_results(served[-1]["body"]) if served else [])], "last_tool_results": len(results)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--claude", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--ramp", type=int, default=10000)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--scenario", default="compact")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = [probe(args, name, VARIANTS[name], out) for name in args.variants.split(",")]
    (out / f"probe-report-{args.scenario}.json").write_text(json.dumps(report, indent=2))
    for row in report:
        print(json.dumps({k: row[k] for k in ("variant", "exit", "result", "compaction_at_prev_input")}))
        print("  bash result chars", row["bash_big_result"]["chars"], "read result chars",
              row["read_big_result"]["chars"], "persisted", row["persisted_files"][:3])
    return 0


if __name__ == "__main__":
    sys.exit(main())
