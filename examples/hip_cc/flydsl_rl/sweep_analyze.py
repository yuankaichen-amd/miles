"""Phase-0 sweep -> training pool, validation split and S_task (flydsl-rl-from-base-plan.md B.2, B.3).

    python3 sweep_analyze.py --sweep sweep-<v>.jsonl --episodes <out>/a/episodes.jsonl <out>/b/episodes.jsonl \
        --qual qual-<v>.jsonl --scan scan.jsonl --gemm-report gemm/gemm_report.json --out-dir <dir>

Per task, over its sweep episodes (B.3 reward without the call bonus, r_task - penalty):
  keep        reward std (population) above --std (0.05), with at least --min-samples finished episodes;
  S_task      max(2, 2 x best correct speedup), capped by the roofline speedup baseline / max(t_SOL, --floor-us)
              where t_SOL exists, never below 1.25 x the best measured speedup (the roofline is an estimate);
  validation  --val-frac (5%) of the kept tasks, stratified over source (A, A2, A3, B, gemm) x bound class;
              strata under 1 / val-frac tasks stay in training.
Writes train.jsonl and val.jsonl (rollout rows with label.s_task and label.phase0) and stats.json (counts, stop
rates, grader seconds, per-family calls and checks).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def source_of(label: dict) -> str:
    return "gemm" if label.get("source") == "gemm" else str(label.get("pipeline"))


def geomean(xs: list[float]) -> float | None:
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else None


def roofline_caps(qual: dict, scan: dict, gemm: dict, rows: list[dict], floor_us: float) -> dict:
    """task_id -> best achievable speedup over the provided baseline, from t_SOL (None when unknown)."""
    caps = {}
    for row in rows:
        label = row["label"]
        q = qual.get(label["task_id"]) or {}
        base_ms = [c["execution_time_ms"] for c in q.get("baseline_cases") or []]
        if label.get("source") == "gemm":
            tsol = [c["tsol_us"] for c in (gemm.get(label["task_id"]) or {}).get("cases", [])]
        else:
            t = (scan.get(label.get("source_task_id")) or {}).get("tsol_us")
            tsol = [t] if t else []
        if base_ms and len(tsol) == len(base_ms):
            caps[label["task_id"]] = geomean([b * 1000 / max(t, floor_us) for b, t in zip(base_ms, tsol)])
        else:
            caps[label["task_id"]] = None
    return caps


def s_task_of(best: float | None, cap: float | None) -> tuple[float, bool]:
    s = max(2.0, 2.0 * (best or 0.0))
    capped = False
    if cap:
        limit = max(cap, 1.25 * (best or 0.0))
        if limit < s:
            s, capped = limit, True
    return round(max(s, 1.1), 4), capped


def stratified_val(keys: list[tuple[str, str]], frac: float, seed: int) -> set[int]:
    """Indices of a frac sample stratified over keys (largest remainder over the eligible strata). Strata smaller
    than 1 / frac tasks are never sampled, so a handful of tasks (e.g. the 4 B tasks) cannot force a pick."""
    groups = defaultdict(list)
    for i, k in enumerate(keys):
        groups[k].append(i)
    groups = {k: v for k, v in groups.items() if len(v) * frac >= 1}
    total = round(sum(map(len, groups.values())) * frac)
    quota = {k: len(v) * frac for k, v in groups.items()}
    take = {k: int(q) for k, q in quota.items()}
    for k in sorted(quota, key=lambda k: quota[k] - take[k], reverse=True)[: total - sum(take.values())]:
        take[k] += 1
    rng = random.Random(seed)
    picked = set()
    for k in sorted(groups):
        picked.update(rng.sample(groups[k], take[k]))
    return picked


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True)
    ap.add_argument("--episodes", nargs="+", required=True)
    ap.add_argument("--qual", required=True)
    ap.add_argument("--scan", required=True)
    ap.add_argument("--gemm-report", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--std", type=float, default=0.05)
    ap.add_argument("--min-samples", type=int, default=4)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--floor-us", type=float, default=2.0, help="per-kernel time floor for the roofline cap")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows = [json.loads(line) for line in open(args.sweep)]
    qual = {r["task_id"]: r for r in map(json.loads, open(args.qual))}
    scan = {r["task_id"]: r for r in map(json.loads, open(args.scan))}
    gemm = {r["task_id"]: r for r in json.load(open(args.gemm_report))}
    caps = roofline_caps(qual, scan, gemm, rows, args.floor_us)

    episodes = defaultdict(dict)
    for path in args.episodes:
        for line in open(path):
            e = json.loads(line)
            episodes[e["task_id"]][e.get("sample")] = e

    kept, stats_rows = [], []
    drop = Counter()
    by_family = defaultdict(lambda: {"episodes": 0, "calls": 0, "checks": 0})
    all_eps = []
    for row in rows:
        label = row["label"]
        eps = list(episodes.get(label["task_id"], {}).values())
        all_eps += eps
        fam = by_family[label["family"]]
        for e in eps:
            fam["episodes"] += 1
            fam["calls"] += e.get("hip_cc_calls") or 0
            fam["checks"] += sum((e.get("hip_cc_checks") or {}).values())
        rewards = [(e.get("hip_cc_r_task") or 0.0) - (e.get("hip_cc_penalty") or 0.0) for e in eps]
        correct = [e.get("hip_cc_speedup") for e in eps if e.get("hip_cc_correct") and e.get("hip_cc_speedup")]
        best = max(correct) if correct else None
        std = statistics.pstdev(rewards) if len(rewards) > 1 else 0.0
        s_task, capped = s_task_of(best, caps.get(label["task_id"]))
        phase0 = {"n": len(eps), "mean": round(statistics.fmean(rewards), 4) if rewards else None,
                  "std": round(std, 4), "correct": len(correct), "best_speedup": best,
                  "roofline_cap": caps.get(label["task_id"]), "s_task_capped": capped}
        stats_rows.append({"task_id": label["task_id"], "source": source_of(label), "bound": label["bound"],
                           "s_task": s_task, **phase0})
        if len(eps) < args.min_samples:
            drop["incomplete"] += 1
        elif std <= args.std:
            drop["all_zero" if not any(rewards) else "low_std"] += 1
        else:
            kept.append({**row, "label": {**label, "s_task": s_task, "phase0": phase0}})

    keys = [(source_of(r["label"]), str(r["label"]["bound"])) for r in kept]
    val_idx = stratified_val(keys, args.val_frac, args.seed)
    train = [r for i, r in enumerate(kept) if i not in val_idx]
    val = [r for i, r in enumerate(kept) if i in val_idx]

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", train), ("val", val)):
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in part))
    (out / "tasks.jsonl").write_text("".join(json.dumps(r) + "\n" for r in stats_rows))

    n = len(all_eps) or 1
    grader_s = sorted(((e.get("hip_cc_grade_reply") or {}).get("grader_s") or 0.0) for e in all_eps)
    stats = {
        "tasks": len(rows), "episodes": len(all_eps), "kept": len(kept), "train": len(train), "val": len(val),
        "dropped": dict(drop),
        "kept_by_source": dict(Counter(source_of(r["label"]) for r in kept)),
        "val_by_stratum": {f"{s}/{b}": c for (s, b), c in sorted(Counter(keys[i] for i in val_idx).items())},
        "mfma50_share_kept": round(sum(bool(r["label"].get("mfma50")) for r in kept) / max(1, len(kept)), 4),
        "context_stop_rate": round(sum(e.get("hip_cc_final_trigger") == "context" for e in all_eps) / n, 4),
        "clock_stop_rate": round(sum(e.get("hip_cc_final_trigger") == "wall_clock" for e in all_eps) / n, 4),
        "stop_reasons": dict(Counter(str(e.get("hip_cc_stop")) for e in all_eps)),
        "correct_rate": round(sum(bool(e.get("hip_cc_correct")) for e in all_eps) / n, 4),
        "grader_s_mean": round(statistics.fmean(grader_s), 1) if grader_s else None,
        "grader_s_p90": grader_s[int(0.9 * (len(grader_s) - 1))] if grader_s else None,
        "s_task_median": statistics.median(r["label"]["s_task"] for r in kept) if kept else None,
        "s_task_capped": sum(r["label"]["phase0"]["s_task_capped"] for r in kept),
        "per_family": {f: {"episodes": v["episodes"], "calls_mean": round(v["calls"] / max(1, v["episodes"]), 1),
                           "checks_mean": round(v["checks"] / max(1, v["episodes"]), 2)}
                       for f, v in sorted(by_family.items())},
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
