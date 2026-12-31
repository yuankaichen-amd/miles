"""Training pool for the FlyDSL RL run from base (flydsl-rl-from-base.plan.md D, Y-8).

From split/{train,val}.jsonl (make_split.py):
1. Decontamination against the held-out evals: the family rule (decontam.reason) re-run on every train_v3 row, and
   token-shingle containment of each reference in the AKA HEAD FlyDSL references and the aka13 references.
2. Hold out the norm, softmax and other families as the unseen-family validation split.
3. Cap every remaining family at ``--cap`` of the pool by a seeded draw stratified by difficulty and bound.
4. Split ``--val-frac`` of the capped pool, stratified by family and bound, as in-family validation.
5. Label every row with its per-case roofline (``roofline``, from reward_replay.py's task_rooflines.jsonl) and
   ``roofline_fallback`` for the tasks that keep the log reward (reward_replay.py's roofline_fallback.txt).

    python3 pool_build.py --split-dir split --scan scan.jsonl --rooflines task_rooflines.jsonl \
        --fallback roofline_fallback.txt --aka-head <aka>/tasks/flydsl --aka13 <workspaces>/aka13-flydsl-47c2658a \
        --out pool
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import decontam

HOLD_OUT = ("norm", "softmax", "other")
TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[^\sA-Za-z0-9_]")
K = 10


def shingles(source: str) -> set[int]:
    toks = TOKEN.findall(decontam._strip_comments(source))
    return {hash(tuple(toks[i:i + K])) for i in range(max(0, len(toks) - K + 1))}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open() if line.strip()]


def allocate(groups: dict, n: int) -> dict:
    """Largest-remainder allocation of n across groups by size."""
    total = sum(len(v) for v in groups.values())
    raw = {k: n * len(v) / total for k, v in groups.items()}
    out = {k: int(x) for k, x in raw.items()}
    for k in sorted(raw, key=lambda k: raw[k] - out[k], reverse=True)[:n - sum(out.values())]:
        out[k] += 1
    return out


def stratified(rows: list[dict], n: int, key, rng: random.Random) -> tuple[list[dict], list[dict]]:
    """(picked, rest): n rows drawn proportionally across ``key`` strata."""
    groups = defaultdict(list)
    for r in rows:
        groups[key(r)].append(r)
    for g in groups.values():
        rng.shuffle(g)
    take = allocate(groups, n)
    picked = [r for k, g in sorted(groups.items(), key=lambda kv: str(kv[0])) for r in g[:take[k]]]
    ids = {id(r) for r in picked}
    return picked, [r for r in rows if id(r) not in ids]


def family_cap(counts: dict[str, int], cap: float) -> int:
    """The largest per-family count c with c <= cap * sum(min(n, c))."""
    c = max(counts.values())
    while c > 0 and c > cap * sum(min(n, c) for n in counts.values()):
        c -= 1
    return c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-dir", required=True)
    ap.add_argument("--scan", required=True)
    ap.add_argument("--rooflines", required=True)
    ap.add_argument("--fallback", required=True)
    ap.add_argument("--aka-head", required=True)
    ap.add_argument("--aka13", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cap", type=float, default=0.30)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--containment-max", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    split = Path(args.split_dir)
    rows = read_jsonl(split / "train.jsonl") + read_jsonl(split / "val.jsonl")
    scan = {r["task_id"]: r for r in read_jsonl(Path(args.scan))}
    roofs = {r["task_id"]: r["cases"] for r in read_jsonl(Path(args.rooflines))}
    fallback = {line.strip() for line in open(args.fallback) if line.strip()}

    evals = {}
    for p in sorted(Path(args.aka_head).rglob("reference.py")):
        evals[f"aka-head/{p.parent.relative_to(args.aka_head)}"] = shingles(p.read_text(errors="replace"))
    for p in sorted(Path(args.aka13).glob("*/reference/model.py")):
        evals[f"aka13/{p.parent.parent.name}"] = shingles(p.read_text(errors="replace"))
    ref_union = set().union(*evals.values())

    dropped, containment, kept = Counter(), [], []
    for r in rows:
        label = r["label"]
        ref = Path(label["workspace_dir"]) / "reference" / "model.py"
        source = ref.read_text(errors="replace") if ref.exists() else ""
        why = None
        srow = scan.get(label.get("source_task_id"))
        if label.get("source") == "train_v3" and srow is not None:
            why = decontam.reason(srow, source)
        mine = shingles(source)
        best, where = 0.0, None
        if mine and mine & ref_union:
            for name, sh in evals.items():
                c = len(mine & sh) / len(mine)
                if c > best:
                    best, where = c, name
        containment.append((best, label["task_id"], where))
        if why is None and best > args.containment_max:
            why = "shingle_containment"
        if why:
            dropped[why] += 1
            continue
        kept.append(r)

    unseen = [r for r in kept if r["label"].get("family") in HOLD_OUT]
    rest = [r for r in kept if r["label"].get("family") not in HOLD_OUT]
    by_fam = defaultdict(list)
    for r in rest:
        by_fam[r["label"]["family"]].append(r)
    c = family_cap({f: len(v) for f, v in by_fam.items()}, args.cap)
    pool = []
    for fam, fr in sorted(by_fam.items()):
        if len(fr) > c:
            fr, _ = stratified(fr, c, lambda r: (r["label"].get("difficulty"), r["label"].get("bound")), rng)
        pool.extend(fr)
    n_val = round(args.val_frac * len(pool))
    val, train = stratified(pool, n_val, lambda r: (r["label"]["family"], r["label"].get("bound")), rng)

    def labelled(r: dict, split_name: str) -> dict:
        label = dict(r["label"], split=split_name)
        cases = roofs.get(label["task_id"])
        if cases:
            label["roofline"] = {"cases": cases}
        else:
            label.pop("roofline", None)
        label["roofline_fallback"] = label["task_id"] in fallback or not cases
        return {**r, "label": label}

    outputs = {"train.jsonl": [labelled(r, "flydsl-train") for r in train],
               "val.jsonl": [labelled(r, "flydsl-val") for r in val],
               "val_unseen.jsonl": [labelled(r, "flydsl-val-unseen") for r in unseen]}
    for name, rs in outputs.items():
        rng.shuffle(rs)
        with open(out / name, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rs)

    def counts(rs, key):
        return dict(sorted(Counter(str(r["label"].get(key)) for r in rs).items()))

    tr = outputs["train.jsonl"]
    mfma_big = sum(1 for r in tr if r["label"].get("bound") == "MFMA"
                   and (scan.get(r["label"].get("source_task_id")) or {}).get("tsol_us", 0) >= 50)
    containment.sort(reverse=True)
    stats = {
        "input_rows": len(rows), "decontam_dropped": dict(dropped), "eval_references": len(evals),
        "eval_references_by_set": dict(Counter(k.split("/")[0] for k in evals)),
        "containment_max": containment[0][0] if containment else None,
        "containment_top5": [[round(b, 3), t, w] for b, t, w in containment[:5]],
        "held_out_unseen": len(unseen), "held_out_by_family": counts(unseen, "family"),
        "family_cap": c, "pool_after_cap": len(pool), "val_in_family": len(val), "train": len(train),
        "train_by_family": counts(tr, "family"), "train_by_bound": counts(tr, "bound"),
        "train_by_difficulty": counts(tr, "difficulty"), "train_by_pipeline": counts(tr, "pipeline"),
        "val_by_family": counts(outputs["val.jsonl"], "family"),
        "train_mfma_sol_ge_50us_share": round(mfma_big / len(tr), 3) if tr else None,
        "train_with_roofline": sum(1 for r in tr if not r["label"]["roofline_fallback"]),
        "train_roofline_fallback": sum(1 for r in tr if r["label"]["roofline_fallback"]),
        "seed": args.seed, "cap": args.cap, "val_frac": args.val_frac,
    }
    json.dump(stats, open(out / "stats.json", "w"), indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
