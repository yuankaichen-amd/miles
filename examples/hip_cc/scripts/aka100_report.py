"""Summarize an AKA 1.0.0 eval out dir ({a,b}/episodes.jsonl) in the format of docs/aka-1.0.0-base-eval-results.md.

The last graded row per (arm, task, sample) counts; dropped rows only count as missing. A
missing speedup counts as 0 in means and medians and is left out of geometric means, as in that doc. With --opus data.json (the
AgentKernelArena v0 leaderboard file) also prints the shared-task comparison against Opus 5.5.
    python aka100_report.py <out_dir> [--name NAME] [--compare <out_dir> ...] [--opus data.json] [--json out.json]
"""

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

OPUS_CONFIG = "claude_code__claude-opus-5-5__high__flydsl__651ca7abf0df"


def load(out_dir):
    rows = {}
    for arm in "ab":
        path = Path(out_dir) / arm / "episodes.jsonl"
        if not path.exists():
            continue
        for line in path.open():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if "dropped" in r:
                continue
            rows[(arm, r["task_id"], str(r["sample"]))] = {
                "arm": arm,
                "task": r["task_id"],
                "correct": str(r.get("hip_cc_correct")) == "True",
                "speedup": float(r["hip_cc_speedup"]) if r.get("hip_cc_speedup") not in (None, "None", "") else 0.0,
                "reward": float(r.get("reward") or 0.0),
            }
    return list(rows.values())


def gmean(xs):
    xs = [x for x in xs if x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float("nan")


def summary(rows, expected_per_arm=124):
    out = {"arms": {}}
    for arm in "ab":
        rs = [r for r in rows if r["arm"] == arm]
        out["arms"][arm] = {
            "graded": len(rs),
            "correct": sum(r["correct"] for r in rs),
            "reward_mean": statistics.fmean(r["reward"] for r in rs) if rs else float("nan"),
        }
    correct = [r["speedup"] for r in rows if r["correct"]]
    graded = [r["speedup"] for r in rows]
    out.update(
        graded=len(rows),
        expected=2 * expected_per_arm,
        correct=sum(r["correct"] for r in rows),
        reward_mean=statistics.fmean(r["reward"] for r in rows) if rows else float("nan"),
        correct_speedup={"n": len(correct), "mean": statistics.fmean(correct) if correct else float("nan"),
                         "geomean": gmean(correct), "median": statistics.median(correct) if correct else float("nan")},
        graded_speedup={"n": len(graded), "mean": statistics.fmean(graded) if graded else float("nan"),
                        "median": statistics.median(graded) if graded else float("nan")},
        faster=sum(s > 1 for s in correct),
    )
    return out


def per_task(rows):
    tasks = defaultdict(list)
    for r in rows:
        tasks[r["task"]].append(r)
    return tasks


def print_summary(name, s):
    print(f"## {name}\n")
    print("| | Episodes graded | Correct | Mean reward |\n|---|---|---|---|")
    for arm, a in s["arms"].items():
        print(f"| Runner {arm} | {a['graded']} / {s['expected'] // 2} | {a['correct']} | {a['reward_mean']:.4f} |")
    pct = 100 * s["correct"] / s["graded"] if s["graded"] else float("nan")
    print(f"| **Total** | **{s['graded']} / {s['expected']}** | **{s['correct']} ({pct:.1f}%)** | **{s['reward_mean']:.4f}** |\n")
    c, g = s["correct_speedup"], s["graded_speedup"]
    print("| | n | Mean | Geometric mean | Median |\n|---|---|---|---|---|")
    print(f"| Correct episodes | {c['n']} | {c['mean']:.3f} | {c['geomean']:.3f} | {c['median']:.3f} |")
    print(f"| All graded episodes | {g['n']} | {g['mean']:.3f} | | {g['median']:.3f} |\n")
    print(f"{s['faster']} of the {c['n']} correct episodes are faster than the reference.\n")


def opus_records(path):
    """task_id -> the Opus 5.5 FlyDSL record (kernels.tasks[task].entries / failed) from the leaderboard data.json."""
    tasks = json.load(open(path))["kernels"]["tasks"]
    found = {}
    for tid, t in tasks.items():
        if not tid.startswith("flydsl/"):
            continue
        for rec in (t.get("entries") or []) + (t.get("failed") or []):
            if rec.get("config_id") == OPUS_CONFIG:
                found[tid] = rec
    return found


def model_on_tasks(rows, tasks):
    rs = [r for r in rows if r["task"] in tasks]
    correct = [r["speedup"] for r in rs if r["correct"] and r["speedup"]]
    best = {}
    for r in rs:
        if r["correct"] and r["speedup"]:
            best[r["task"]] = max(best.get(r["task"], 0), r["speedup"])
    return {
        "graded": len(rs), "correct": sum(r["correct"] for r in rs),
        "mean": statistics.fmean(correct) if correct else float("nan"), "geomean": gmean(correct),
        "median": statistics.median(correct) if correct else float("nan"),
        "reward": statistics.fmean(r["reward"] for r in rs) if rs else float("nan"),
        "best_tasks": len(best), "best_geomean": gmean(list(best.values())),
        "tasks_graded": len({r["task"] for r in rs}),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out_dir")
    p.add_argument("--name", default="model")
    p.add_argument("--compare", nargs="*", default=[], help="NAME=out_dir")
    p.add_argument("--opus", default=None)
    p.add_argument("--json", default=None)
    p.add_argument("--tasks", default="/shared_inference/yuankach/glm53/datasets/flydsl/evals/aka-1.0.0/aka-1.0.0.jsonl")
    a = p.parse_args()

    models = {a.name: load(a.out_dir)}
    for spec in a.compare:
        n, d = spec.split("=", 1)
        models[n] = load(d)
    result = {}
    for n, rows in models.items():
        result[n] = summary(rows)
        print_summary(n, result[n])

    if a.opus:
        opus = opus_records(a.opus)
        all_tasks = {json.loads(line)["label"]["task_id"] for line in open(a.tasks) if line.strip()}
        shared = set(opus) & all_tasks
        oc = [float(opus[t]["speedup"]) for t in shared if opus[t].get("correct") and opus[t].get("speedup")]
        print(f"## Shared with Opus ({len(shared)} tasks; Opus has {len(opus)} flydsl records)\n")
        print("| | Correct | Speedup on correct: mean | geomean | median | Score / reward mean | Best of 4: tasks, geomean |")
        print("|---|---|---|---|---|---|---|")
        sc = [float(opus[t].get("score") or 0) for t in shared]
        print(f"| Opus 5.5 (1 attempt per task) | {len(oc)} / {len(shared)} | {statistics.fmean(oc):.3f} | {gmean(oc):.3f} |"
              f" {statistics.median(oc):.3f} | {statistics.fmean(sc):.3f} | |")
        result["opus_shared"] = {"tasks": len(shared), "correct": len(oc)}
        for n, rows in models.items():
            m = model_on_tasks(rows, shared)
            result[f"{n}_shared"] = m
            print(f"| {n}, per sample | {m['correct']} / {m['graded']} graded | {m['mean']:.3f} | {m['geomean']:.3f} |"
                  f" {m['median']:.3f} | {m['reward']:.3f} | {m['best_tasks']} / {m['tasks_graded']}, {m['best_geomean']:.3f} |")
        print()
    if a.json:
        json.dump(result, open(a.json, "w"), indent=2)


if __name__ == "__main__":
    main()
