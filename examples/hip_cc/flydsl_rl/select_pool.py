"""Pick the phase-0 sweep tasks from the pool scan (plan B.2): about 2,500, stratified, MFMA oversampled.

    python3 select_pool.py --scan scan.jsonl --out sweep.txt [--n 2470] [--seed 0]

Rows dropped by decontamination or with fp64 references are out. train_v3 repeats references heavily (18,404 rows,
5,570 distinct references), so one row is kept per (pipeline, reference); for B the seed with the median latency.
Every MFMA-bound row with SOL >= 50 us and every B row is taken; the rest is drawn proportionally across
pipeline x difficulty x bound class.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict


def bound_class(r: dict) -> str:
    if not r.get("meta_ok"):
        return "unknown"
    if r.get("mfma50"):
        return "mfma50"
    return {"MFMA": "mfma_small", "memory": "memory"}.get(r.get("bound"), "vector")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scan", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--n", type=int, default=2470)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rows = [json.loads(x) for x in open(args.scan)]
    kept = [r for r in rows if r["drop"] is None and not r["fp64"]]
    groups = defaultdict(list)
    for r in kept:
        groups[(r["pipeline"], r["ref_sha"])].append(r)
    unique = []
    for (pipeline, _), rs in sorted(groups.items()):
        rs.sort(key=lambda r: (r.get("seed_latency_ms") or 0.0, r["task_id"]))
        unique.append(rs[len(rs) // 2] if pipeline == "B" else min(rs, key=lambda r: r["task_id"]))
    must = [r for r in unique if r["pipeline"] == "B" or bound_class(r) == "mfma50"]
    rest = [r for r in unique if r not in must]
    strata = defaultdict(list)
    for r in rest:
        strata[(r["pipeline"], r["difficulty"], bound_class(r))].append(r)
    budget = max(0, args.n - len(must))
    rng = random.Random(args.seed)
    picked = list(must)
    for key, rs in sorted(strata.items()):
        rng.shuffle(rs)
        picked += rs[:round(budget * len(rs) / len(rest))]
    with open(args.out, "w") as f:
        f.writelines(r["task_id"] + "\n" for r in sorted(picked, key=lambda r: r["task_id"]))
    stats = {"rows": len(rows), "kept_rows": len(kept), "unique_pipeline_ref": len(unique), "must": len(must),
             "picked": len(picked), "by_pipeline": Counter(r["pipeline"] for r in picked),
             "by_bound": Counter(bound_class(r) for r in picked),
             "by_family": Counter(r["family"] for r in picked),
             "unique_by_pipeline": Counter(r["pipeline"] for r in unique),
             "unique_by_bound": Counter(bound_class(r) for r in unique),
             "perturbed_case": Counter(bool(r.get("perturb_ok")) for r in picked)}
    print(json.dumps(stats, indent=1, default=dict))


if __name__ == "__main__":
    main()
