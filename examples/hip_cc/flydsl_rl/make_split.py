"""Train/val split of the qualified FlyDSL pool with S_task from the roofline cap alone (no phase-0 sweep).

S_task = max(--s-floor, cap) where cap = geomean(baseline / max(t_SOL, --floor-us)); a task without a roofline gets
--s-default. Validation is a --val-frac sample stratified over (source, bound), skipping strata under 1 / frac.
"""

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

from sweep_analyze import roofline_caps, source_of, stratified_val


def s_task(cap: float | None, s_floor: float, s_default: float) -> float:
    return s_default if cap is None else round(max(s_floor, cap), 3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--qual", required=True)
    ap.add_argument("--scan", required=True)
    ap.add_argument("--gemm-report", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--floor-us", type=float, default=2.0)
    ap.add_argument("--s-floor", type=float, default=2.0)
    ap.add_argument("--s-default", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows = [json.loads(line) for line in open(args.pool)]
    qual = {r["task_id"]: r for r in map(json.loads, open(args.qual))}
    scan = {r["task_id"]: r for r in map(json.loads, open(args.scan))}
    gemm = {r["task_id"]: r for r in json.load(open(args.gemm_report))}
    caps = roofline_caps(qual, scan, gemm, rows, args.floor_us)
    rows = [{**r, "label": {**r["label"], "s_task": s_task(caps.get(r["label"]["task_id"]), args.s_floor,
                                                           args.s_default),
                            "roofline_cap": caps.get(r["label"]["task_id"])}} for r in rows]

    keys = [(source_of(r["label"]), str(r["label"]["bound"])) for r in rows]
    val_idx = stratified_val(keys, args.val_frac, args.seed)
    train = [r for i, r in enumerate(rows) if i not in val_idx]
    val = [r for i, r in enumerate(rows) if i in val_idx]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", train), ("val", val)):
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in part))

    s = [r["label"]["s_task"] for r in rows]
    stats = {
        "tasks": len(rows), "train": len(train), "val": len(val),
        "no_roofline": sum(r["label"]["roofline_cap"] is None for r in rows),
        "at_s_floor": sum(r["label"]["roofline_cap"] is not None and r["label"]["s_task"] == args.s_floor
                          for r in rows),
        "s_task_quartiles": statistics.quantiles(s, n=4),
        "val_by_stratum": {f"{a}/{b}": c for (a, b), c in sorted(Counter(keys[i] for i in val_idx).items())},
        "strata": {f"{a}/{b}": c for (a, b), c in sorted(Counter(keys).items())},
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
