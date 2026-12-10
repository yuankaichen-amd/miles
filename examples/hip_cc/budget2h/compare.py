"""Pair the 2 h rerun with the 1 h base eval on the same task/sample (pairs.jsonl).

Per episode, from episodes.jsonl / agent_episodes.jsonl and the episode's log_dir (events.jsonl, stream.jsonl,
workspace.diff): correctness, speedup and reward; stop reason, wall time used and minutes unused; best
grader-confirmed speedup by minute; checks and passing kernels; solution diff size; time of first and last
solution edit; structural levers declined (lever word near decline language, as in the base-opt analysis) and the
stop language of the last five messages. Light JSON parsing only.

    python3 compare.py [--h1 DIR ...] [--h2 DIR] [--json out.json]
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVAL = Path("/shared_inference/yuankach/glm53/hip-cc/phase0/aka-1.0.0-eval")
MINUTES = (15, 30, 45, 60, 75, 90, 105, 120)

LEVER = re.compile(r"(software[- ]pipelin\w*|deeper pipelin\w*|pipelin\w*|double[- ]buffer\w*|triple[- ]buffer\w*|"
                   r"multi[- ]stage|persistent (kernel|schedul\w*|CTA|grid|loop)|stream-?k\b|restructur\w*|rewrit\w*|"
                   r"redesign\w*|fus(e|ed|ing|ion)\b|merg\w+ (the )?(two |both )?kernels|single[- ]kernel|one kernel|"
                   r"warp[- ]speciali\w*|whole[- ]page)", re.I)
DECLINE = re.compile(r"(too (risky|invasive|large|big|complex|ambitious|expensive|much (work|code|change|risk))|"
                     r"out of (reach|scope)|can'?t (safely|validate|verify|complete|finish|afford)|"
                     r"couldn'?t (safely|validate|finish)|not enough time|"
                     r"(won'?t|wouldn'?t|doesn'?t|don'?t) (fit|finish|have (the )?time)|not worth (it|the|a)|"
                     r"(beyond|exceeds?) (the |my )?(remaining )?(time|budget)|"
                     r"would (need|require|take) (a |an )?(full|major|large|big|substantial|deep|fundamental|complete|significant)|"
                     r"needs? (a |an )?(full|major|fundamental|complete|deep) (re|rewrite|restructur|redesign)|"
                     r"not feasible|infeasible|"
                     r"(skip|skipping|forgo|defer|rule out|ruled out|reject|rejected|abandon\w*) (it|this|that|the|a)\b)", re.I)
TIME_WORDS = re.compile(r"(\d+\s*(min\w*|m)\s*(left|remain\w*)|remaining (time|budget|minutes)|time (left|remaining|budget)|"
                        r"deadline|out of time|\bbudget\b|enough time)", re.I)
STOP = {"time_reserve": r"(\d+\s*min\w*\s*(left|remain)|remaining (time|budget)|time left|too (risky|large|invasive)|"
                        r"risk(y)? (now|this late)|not enough time|limited time)",
        "plateau_or_bound": r"(plateau|near (the )?(roofline|peak|limit|bandwidth)|bandwidth[- ]bound|memory[- ]bound|"
                            r"launch[- ]bound|fixed[- ]cost|no further (wins|gains|improvement)|diminishing|at parity|"
                            r"within (run-to-run )?noise|already (near|optimal|close))"}


def ts(s: str) -> float:
    return datetime.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def gm(xs):
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float("nan")


def best_reached_min(points: list) -> float | None:
    """Minute the best grader-confirmed speedup was first reached."""
    points = sorted((t, sp) for t, sp in points if sp)
    if not points:
        return None
    top = max(sp for _, sp in points)
    return round(next(t for t, sp in points if sp == top) / 60, 1)


def load_runs(dirs: list[Path]) -> tuple[dict, dict]:
    """Last graded (non-dropped) episodes.jsonl row per (task_id, sample), and agent_episodes by episode."""
    rows, agent = {}, {}
    for d in dirs:
        for line in (d / "episodes.jsonl").read_text().splitlines():
            r = json.loads(line)
            if "dropped" not in r and r.get("reward") is not None:
                rows[(r["task_id"], int(r["sample"]))] = r
        for line in (d / "agent_episodes.jsonl").read_text().splitlines():
            a = json.loads(line)
            agent[a["episode"]] = a
    return rows, agent


def episode(row: dict, agent: dict) -> dict:
    a = agent[row["hip_cc_episode"]]
    log = Path(a["log_dir"])
    limit = float(row.get("hip_cc_wall_limit_s") or a.get("wall_limit_s"))
    ev = [json.loads(line) for line in (log / "events.jsonl").read_text().splitlines() if line.strip()]
    t0 = ev[0]["t"]
    perf, corr_fail, corr_ok, best = [], 0, set(), []
    timeouts = 0
    for e in ev:
        if e.get("event") == "check":
            if e.get("kind") == "ok":
                reply = e.get("reply") or {}
                if e["action"] == "performance" and reply.get("correct"):
                    perf.append((e["t"] - t0, reply.get("speedup_geomean")))
                elif e["action"] == "correctness":
                    if e.get("passed"):
                        corr_ok.add(e.get("sha"))
                    else:
                        corr_fail += 1
            else:
                timeouts += 1
        elif e.get("event") == "best":
            best.append((e["t"] - t0, e.get("speedup")))
    curve = {}
    for m in MINUTES:
        sps = [sp for t, sp in perf + best if t <= m * 60 and sp]
        curve[m] = max(sps) if sps else None
    blocks, edits = [], []
    stream = log / "stream.jsonl"
    for line in stream.read_text().splitlines() if stream.exists() else []:
        s = json.loads(line)
        if s.get("type") != "assistant":
            continue
        t = ts(s["timestamp"]) - t0
        for c in s["message"]["content"]:
            if c.get("type") == "thinking":
                blocks.append((t, "thinking", c.get("thinking", "")))
            elif c.get("type") == "text":
                blocks.append((t, "text", c["text"]))
            elif c.get("type") == "tool_use" and c["name"] in ("Edit", "Write", "MultiEdit"):
                path = c["input"].get("file_path", "")
                if "solution" in path and "scratch" not in path:
                    edits.append(t)
    declines = []
    for t, kind, x in blocks:
        for m in DECLINE.finditer(x):
            w = x[max(0, m.start() - 260):m.end() + 200]
            lever = LEVER.search(w)
            if lever:
                declines.append({"t_min": round(t / 60, 1), "kind": kind, "lever": lever.group(0).lower(),
                                 "time": bool(TIME_WORDS.search(w)), "text": " ".join(w.split())[:400]})
                break
    last = " ".join([x for _, k, x in blocks if k == "text"][-5:]).lower()
    try:
        diff = (log / "workspace.diff").read_text(errors="replace")
    except OSError:
        diff = ""
    sol, cur = 0, None
    for line in diff.splitlines():
        if line.startswith("+++ "):
            cur = line[4:]
        elif cur and "scratch" not in cur and not cur.endswith(".md") and line.startswith(("+", "-")) \
                and not line.startswith(("+++", "---")):
            sol += 1
    wall = float((a.get("runner") or {}).get("wall_s") or 0)
    final_texts = [x for _, k, x in blocks if k == "text"]
    return {
        "episode": row["hip_cc_episode"], "log_dir": str(log), "limit_min": limit / 60,
        "correct": bool(row.get("hip_cc_correct")), "speedup": row.get("hip_cc_speedup"), "reward": row.get("reward"),
        "stop": row.get("hip_cc_stop"), "final_trigger": row.get("hip_cc_final_trigger"),
        "wall_min": round(wall / 60, 1), "unused_min": round((limit - wall) / 60, 1),
        "tok_s": row.get("hip_cc_tok_s"), "calls": row.get("hip_cc_calls"), "out_tok": row.get("hip_cc_output_tokens"),
        "perf_checks": len(perf), "check_failures": timeouts, "corr_fail": corr_fail, "passing_kernels": len(corr_ok),
        "curve": curve, "best_t_min": best_reached_min(perf + best),
        "first_edit_min": round(edits[0] / 60, 1) if edits else None,
        "last_edit_min": round(edits[-1] / 60, 1) if edits else None, "edits": len(edits),
        "edits_after_60": sum(t > 3600 for t in edits),
        "sol_diff_lines": sol, "declines": declines, "declines_after_60": sum(d["t_min"] > 60 for d in declines),
        "stop_language": sorted(k for k, p in STOP.items() if re.search(p, last)),
        "final_text": final_texts[-1][-1200:] if final_texts else "",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h1", nargs="+", type=Path, default=[EVAL / "base" / "a", EVAL / "base" / "b"])
    ap.add_argument("--h2", nargs="+", type=Path, default=[EVAL / "base-2h" / "base2h"])
    ap.add_argument("--pairs", type=Path, default=HERE / "pairs.jsonl")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()
    pairs = [json.loads(line) for line in args.pairs.read_text().splitlines() if line.strip()]
    r1, a1 = load_runs(args.h1)
    r2, a2 = load_runs(args.h2)
    out = []
    for p in pairs:
        key = (p["task_id"], int(p["sample"]))
        rec = {"task_id": p["task_id"], "sample": p["sample"], "family": p["family"], "why": p["why"]}
        rec["h1"] = episode(r1[key], a1) if key in r1 else None
        rec["h2"] = episode(r2[key], a2) if key in r2 else None
        out.append(rec)
    done = [r for r in out if r["h1"] and r["h2"]]
    print(f"{len(done)} of {len(out)} pairs have both runs\n")
    hdr = f"{'task':52} {'fam':6} {'ok1':>3} {'ok2':>3} {'sp1':>6} {'sp2':>6} {'sp2@60':>6} {'stop1':>9} {'stop2':>9} {'un1':>5} {'un2':>5} {'dec1':>4} {'dec2':>4} {'ed>60':>5} {'tok1':>5} {'tok2':>5}"
    print(hdr)
    for r in out:
        h1, h2 = r["h1"] or {}, r["h2"] or {}

        def stop(h):
            return "-" if not h else ("wall" if h.get("final_trigger") == "wall_clock" else str(h.get("stop")))
        print(f"{r['task_id'].split('/', 2)[2][:50]:52} {r['family'][:6]:6} {int(h1.get('correct', 0)):3} "
              f"{int(h2.get('correct', 0)) if h2 else '-':>3} {h1.get('speedup') or 0:6.3f} {(h2.get('speedup') or 0):6.3f} "
              f"{(h2.get('curve') or {}).get(60) or 0:6.3f} {stop(h1):>9} {stop(h2):>9} {h1.get('unused_min', 0):5.1f} "
              f"{h2.get('unused_min', 0) if h2 else 0:5.1f} {len(h1.get('declines', [])):4} {len(h2.get('declines', [])) if h2 else 0:4} "
              f"{h2.get('edits_after_60', 0) if h2 else 0:5} {h1.get('tok_s') or 0:5.0f} {(h2.get('tok_s') or 0) if h2 else 0:5.0f}")
    if done:
        def agg(k, f=lambda x: x):
            return [f(r[k]) for r in done]
        sp1 = [r["h1"]["speedup"] if r["h1"]["correct"] else None for r in done]
        sp2 = [r["h2"]["speedup"] if r["h2"]["correct"] else None for r in done]
        print(f"\ncorrect {sum(r['h1']['correct'] for r in done)} vs {sum(r['h2']['correct'] for r in done)}; "
              f"geomean speedup over correct {gm(sp1):.3f} vs {gm(sp2):.3f}; "
              f"mean reward {sum(r['h1']['reward'] for r in done) / len(done):.4f} vs {sum(r['h2']['reward'] for r in done) / len(done):.4f}")
        for m in MINUTES:
            c1 = [r["h1"]["curve"].get(m) or r["h1"]["curve"].get(str(m)) or 1.0 for r in done]
            c2 = [r["h2"]["curve"].get(m) or r["h2"]["curve"].get(str(m)) or 1.0 for r in done]
            print(f"  best grader-confirmed by minute {m:3}: 1h {gm(c1):.3f}  2h {gm(c2):.3f}")
    if args.json:
        args.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
