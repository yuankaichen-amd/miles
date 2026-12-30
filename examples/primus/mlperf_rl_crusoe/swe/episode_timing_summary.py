#!/usr/bin/env python3
"""Summarize the per-episode phase timings that swe_agents writes with episode_timing_tsv.

Prints median, p90 and max of each phase (seconds) and the container overhead as a share of episode time.
usage: episode_timing_summary.py <episode_timing.tsv> [--server swe_agents_train|swe_agents_val] [--since <unix ts>]
"""

import argparse
import csv
import statistics

PHASES = [
    "ray_queue",
    "agent_image_ready",
    "agent_create_to_start",
    "agent_script",
    "oh_model_call",
    "oh_command_exec",
    "oh_runtime_setup",
    "agent_chown",
    "agent_exit",
    "copy_out",
    "rw_rmtree",
    "handoff",
    "eval_image_ready",
    "eval_create_to_start",
    "eval_input_wait",
    "test_run",
    "eval_script_tail",
    "eval_chown",
    "eval_exit",
    "runner_return",
    "scoring",
    "episode_total",
]
# Time an episode spends on starting, handing back and tearing down sandboxes rather than on the agent or the tests.
# The eval container starts with the agent container, so only its post-agent phases are on the episode's path.
OVERHEAD = [
    "agent_image_ready",
    "agent_create_to_start",
    "agent_chown",
    "agent_exit",
    "copy_out",
    "rw_rmtree",
    "handoff",
    "eval_input_wait",
    "eval_script_tail",
    "eval_chown",
    "eval_exit",
    "runner_return",
]


def pct(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(round(q * (len(values) - 1))))]


def num(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tsv")
    parser.add_argument("--server")
    parser.add_argument("--since", type=float)
    args = parser.parse_args()
    with open(args.tsv) as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    if args.server:
        rows = [r for r in rows if r["server"] == args.server]
    if args.since:
        rows = [r for r in rows if (num(r["request_ts"]) or 0) >= args.since]
    n = len(rows)
    removed = sum(r["rw_removed"] == "1" for r in rows)
    timed_out = sum(r["eval_timed_out"] in ("1", "True") for r in rows)
    resolved = sum(r["resolved"] in ("1", "True") for r in rows)
    print(f"episodes {n}  resolved {resolved}  test timeouts {timed_out}  per-episode folders removed {removed}/{n}")
    print(f"{'phase':24s} {'n':>5s} {'median':>9s} {'p90':>9s} {'max':>9s}")
    for phase in PHASES:
        values = [v for v in (num(r.get(phase)) for r in rows) if v is not None]
        if values:
            print(
                f"{phase:24s} {len(values):5d} {statistics.median(values):9.2f} {pct(values, 0.9):9.2f} {max(values):9.2f}"
            )
    shares, total_overhead, total_time = [], 0.0, 0.0
    for r in rows:
        total = num(r.get("episode_total"))
        if not total:
            continue
        overhead = sum(num(r.get(p)) or 0.0 for p in OVERHEAD)
        shares.append(overhead / total)
        total_overhead += overhead
        total_time += total
    if shares:
        print(
            f"container overhead: {100 * total_overhead / total_time:.2f}% of summed episode time; per episode median "
            f"{100 * statistics.median(shares):.2f}%, p90 {100 * pct(shares, 0.9):.2f}%, max {100 * max(shares):.2f}%"
        )


if __name__ == "__main__":
    main()
