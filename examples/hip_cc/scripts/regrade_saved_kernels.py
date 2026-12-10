"""Final-grade saved kernels of dropped eval episodes, without rerunning the episodes.

For each (arm, task_id, sample) with no graded row in ``<out>/<arm>/episodes.jsonl``, take the newest attempt in
``agent_episodes.jsonl`` whose ``log_dir`` holds ``kernel.bundle`` (the exact ``code`` its final /grade sent) and
send that through ``GradeQueue``, the eval's own final-grade path. With ``CC_REWARD_KERNEL=last`` and the default
score reward, the episode's reward is the grade's ``score``. Results go to ``<out>/regrade.jsonl``, one row per
sample, in the ``episodes.jsonl`` row format plus ``regraded_from`` (the attempt's log dir).

    HIP_SF_URL_FILE=... HIP_SANDBOX_TOKEN_FILE=... python3 regrade_saved_kernels.py <out> <tasks.jsonl> [--dry-run]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hip_cc_agent import GRADE_ATTEMPT_S, GRADE_DEADLINE_S, GradeQueue  # noqa: E402
from hip_grader_client import GraderClient  # noqa: E402


def rows(path: Path):
    try:
        lines = path.open()
    except FileNotFoundError:
        return
    for line in lines:
        try:
            yield json.loads(line)
        except ValueError:
            continue


def pending(out: Path) -> list[dict]:
    done = {(r["arm"], r["task_id"], str(r["sample"])) for r in rows(out / "regrade.jsonl") if r.get("reward") is not None}
    jobs = []
    for arm in ("a", "b"):
        samples = {}
        graded = set()
        for r in rows(out / arm / "episodes.jsonl"):
            key = (r["task_id"], str(r["sample"]))
            if "dropped" in r:
                samples.setdefault(r.get("hip_cc_episode"), key)
            else:
                graded.add(key)
        latest: dict[tuple, dict] = {}
        for r in rows(out / arm / "agent_episodes.jsonl"):
            key = samples.get(r.get("episode"))
            if key is None or key in graded or (arm, *key) in done:
                continue
            kernel = Path(r.get("log_dir") or "") / "kernel.bundle"
            if kernel.is_file() and r.get("started", 0) >= latest.get(key, {}).get("started", -1):
                latest[key] = {**r, "kernel": str(kernel)}
        for (task_id, sample), r in sorted(latest.items()):
            jobs.append({"arm": arm, "task_id": task_id, "sample": sample, "episode": r["episode"],
                         "kernel": r["kernel"], "log_dir": r["log_dir"]})
    return jobs


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("tasks", type=Path)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    labels = {r["label"]["task_id"]: r["label"] for r in rows(args.tasks)}
    jobs = pending(args.out)
    print(f"{len(jobs)} samples to re-grade; attempt {GRADE_ATTEMPT_S / 60:.0f} min, "
          f"deadline {GRADE_DEADLINE_S / 60:.0f} min; grader {os.environ.get('HIP_SF_URL_FILE')}", flush=True)
    for j in jobs:
        print(f"  {j['arm']} {j['task_id']} sample {j['sample']} <- {j['kernel']}", flush=True)
    if args.dry_run or not jobs:
        return 0
    grades = GradeQueue(GraderClient(pool_size=len(jobs)), concurrency=len(jobs))

    async def one(j: dict) -> dict:
        label = labels[j["task_id"]]
        started = time.time()
        payload = {"episode": f"{j['episode']}-regrade", "task_id": j["task_id"],
                   "task_version": label["task_version"], "code": Path(j["kernel"]).read_text()}
        grade, attempts = await grades.grade(payload)
        row = {"arm": j["arm"], "task_id": j["task_id"], "sample": j["sample"], "hip_cc_episode": j["episode"],
               "regraded_from": j["log_dir"], "grade_attempts": attempts, "wall_s": round(time.time() - started, 1)}
        if grade is None:
            row.update({"reward": None, "dropped": "final_grade_unavailable"})
        else:
            row.update({"reward": float(grade["score"]), "hip_cc_graded": "final",
                        "hip_cc_compiled": grade.get("compiled"), "hip_cc_correct": grade.get("correct"),
                        "hip_cc_speedup": grade.get("speedup"), "grade_reply": grade})
        with (args.out / "regrade.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"{time.strftime('%FT%TZ', time.gmtime())} {j['arm']} {j['task_id']} {j['sample']}: "
              f"{row.get('dropped') or ('correct' if row['hip_cc_correct'] else 'incorrect')} "
              f"speedup={row.get('hip_cc_speedup')} reward={row['reward']} after {row['wall_s']} s", flush=True)
        return row

    results = await asyncio.gather(*(one(j) for j in jobs))
    return 0 if all(r["reward"] is not None for r in results) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
