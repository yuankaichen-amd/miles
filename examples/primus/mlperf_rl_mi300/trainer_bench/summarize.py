"""Summarize one trainer-bench run: per-step phase times (max and median over ranks), per-rank peak memory, and
GPU busy % / VRAM / power per GPU from the job's rocm-smi samples over each step's actor_train window.

usage: python3 summarize.py <runs/TAG dir> [<gpumon/JOB dir>]
"""

import csv
import glob
import json
import os
import statistics
import sys
from collections import defaultdict


def load_phases(run_dir):
    recs = []
    for path in glob.glob(os.path.join(run_dir, "prof", "phases.*.jsonl")):
        with open(path) as f:
            recs += [json.loads(line) for line in f if line.strip()]
    return recs


def load_gpumon(mon_dir):
    """host -> list of (t, card, busy%, vram_used_GB, power_W)."""
    out = defaultdict(list)
    for path in glob.glob(os.path.join(mon_dir, "*.csv")):
        host = os.path.basename(path)[:-4]
        t = None
        with open(path) as f:
            for line in f:
                if line.startswith("==="):
                    t = int(line.split()[1])
                elif line.startswith("card"):
                    c = line.strip().split(",")
                    try:
                        out[host].append((t, c[0], float(c[2]), int(c[9]) / 1e9, float(c[1])))
                    except (ValueError, IndexError):
                        pass
    return out


def main():
    run_dir = sys.argv[1]
    recs = load_phases(run_dir)
    if not recs:
        print("no phase records")
        return
    by = defaultdict(list)
    for r in recs:
        by[(r["rollout"], r["phase"])].append(r)
    order = ["data_preprocess", "logprob_fwd", "actor_train", "fwd_bwd", "grad_prep", "grad_norm", "optimizer_step"]
    steps = sorted({r["rollout"] for r in recs})
    print(f"## {os.path.basename(run_dir.rstrip('/'))}: {len({r['rank'] for r in recs})} ranks")
    print("step | " + " | ".join(order) + " | peak alloc GB (max rank) | peak reserved GB")
    for s in steps:
        cells = []
        for ph in order:
            v = [r["sec"] for r in by.get((s, ph), [])]
            cells.append(f"{max(v):.1f} (med {statistics.median(v):.1f})" if v else "-")
        mem = [r["mem_gb"] for r in recs if r["rollout"] == s]
        res = [r["reserved_gb"] for r in recs if r["rollout"] == s]
        print(f"{s} | " + " | ".join(cells) + f" | {max(mem):.1f} | {max(res):.1f}")

    last = steps[-1]
    print(f"\nper-rank, step {last}: rank host fwd_bwd optimizer_step peak_alloc peak_reserved")
    ranks = sorted({r["rank"] for r in recs})
    for rk in ranks:
        rr = {r["phase"]: r for r in recs if r["rank"] == rk and r["rollout"] == last}
        fb = rr.get("fwd_bwd", {}).get("sec", float("nan"))
        op = rr.get("optimizer_step", {}).get("sec", float("nan"))
        mem = max(r["mem_gb"] for r in recs if r["rank"] == rk)
        res = max(r["reserved_gb"] for r in recs if r["rank"] == rk)
        print(f"{rk} {rr.get('fwd_bwd', {}).get('host', '?')} {fb:.1f} {op:.1f} {mem:.1f} {res:.1f}")

    if len(sys.argv) > 2:
        mon = load_gpumon(sys.argv[2])
        print("\nGPU busy % / VRAM used GB / power W during actor_train (mean over samples):")
        for s in steps:
            win = by.get((s, "actor_train"))
            if not win:
                continue
            t0 = min(r["start"] for r in win)
            t1 = max(r["start"] + r["sec"] for r in win)
            for host, rows in sorted(mon.items()):
                per = defaultdict(list)
                for t, card, busy, vram, pw in rows:
                    if t0 <= t <= t1:
                        per[card].append((busy, vram, pw))
                line = " ".join(
                    f"{c}:{statistics.mean(x[0] for x in v):.0f}%/{max(x[1] for x in v):.0f}G/{statistics.mean(x[2] for x in v):.0f}W"
                    for c, v in sorted(per.items())
                )
                print(f"step {s} {host} ({t1 - t0:.0f}s): {line}")


if __name__ == "__main__":
    main()
