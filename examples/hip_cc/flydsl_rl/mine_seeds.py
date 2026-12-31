"""Optimize (B) and repair (R) seeds for the FlyDSL RL task mix (flydsl-rl-from-base plan, section D).

    python3 mine_seeds.py scan     --out DIR          # candidates.jsonl from the stored rollouts
    python3 mine_seeds.py select   --out DIR          # selected.jsonl: per (task, mode) a ranked list
    python3 mine_seeds.py regrade  --out DIR [--reserve]   # regrade.jsonl, appended and resumable
    python3 mine_seeds.py finalize --out DIR          # seeds.jsonl, seeded workspaces, train-mix.jsonl

Candidates are the final kernels (``<log_dir>/kernel.bundle``) of non-eval episodes on training-split tasks:
B when the grade passed (compiled, correct, audit true) at a 0.2x-1.5x speedup, R when it failed, sorted from the
grade reply into compile failure, runtime fault and numeric mismatch. Stubs, source-policy rejects and replies
that fit no kind are left out. Selection keeps at most ``PER_TASK`` seeds per task and mode with distinct code,
from different jobs where it can and, for R, the rarest kind first. Every selected seed is graded again on the
training graders (POST /grade, as hip_cc_agent.GradeQueue does); a seed is kept only when the new grade agrees.
The mix holds every training task once as A (from scratch) and the seeds duplicated to 60/25/15 episode shares,
the R share split equally between the three kinds.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import random
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

LOGS = Path("/shared_inference/yuankach/glm53/logs")
BASE = Path("/shared_inference/yuankach/glm53/hip-cc/rl-main/flydsl-base")
CHUNK_LOGS = {"glm53-flydsl-rl-base": BASE / "chunks.log",
              "glm53-flydsl-bench-b": Path("/shared_inference/yuankach/glm53/hip-cc/fast/chunks.log")}
POOL = BASE / "pool-v2"
WORKSPACES = Path("/shared_inference/yuankach/glm53/datasets/flydsl/workspaces")
GRADER_URL_FILE = BASE.parent / "aka-v3-baseline" / "grader-url.txt"
GRADER_TOKEN_FILE = Path.home() / ".hip_cc" / "aka_flydsl_eval_token"

B_RANGE = (0.2, 1.5)
PER_TASK = 2
KINDS = ("compile", "runtime", "numeric")
SHARES = {"A": 0.60, "B": 0.25, "R": 0.15}
MODES = {"B": "optimize", "R": "repair"}
BUNDLE_LIMIT = 4 * 1024 * 1024
GRADE_BACKOFF_S = (30, 60, 120, 240, 480)
GRADE_ATTEMPT_S = 20 * 60

STUB = ("unimplemented", "returned none")
POLICY = ("non-preparation pytorch operation", "must execute flydsl", "not ctypes")
RUNTIME = ("hsa_status_error", "memory_fault", "memory access fault", "terminated by a signal", "arena_eval_result",
           "acceleratorerror", "cuda error", "hiperror", "illegal memory access", "segmentation fault", "core dumped",
           "timed out", "timeout", "modified a read-only input", "page not present")
NUMERIC = ("correctness failed for", "not close", "mismatched elements", "non-finite")
EXCEPTION = re.compile(r"^\s*(?:[\w.]+\.)?(\w+(?:Error|Exception))\b", re.M)


def failure_text(grade: dict) -> str:
    out = grade.get("failure_output") if isinstance(grade.get("failure_output"), dict) else {}
    return "\n".join(str(x or "") for x in (grade.get("summary"), grade.get("reason"), out.get("exception"),
                                            out.get("stderr_tail"), "\n".join(map(str, out.get("lines") or []))))


def passed(grade: dict) -> bool:
    return grade.get("compiled") is True and grade.get("correct") is True and grade.get("audit") is True


def failure_kind(grade: dict) -> str | None:
    """compile, runtime or numeric for a failed grade; None for a stub, a policy reject or anything else.

    The grader's compile stage only imports solution/; FlyDSL traces and builds the kernel on its first call, so a
    DSL/MLIR error or a Python exception raised in the correctness stage before any GPU fault is a compile failure
    too. A GPU fault, a crashed or hung process and a write to a read-only input are runtime faults; outputs that
    ran but disagree with the reference are a numeric mismatch."""
    if passed(grade):
        return None
    text = failure_text(grade).lower()
    if any(m in text for m in STUB):
        return None
    if grade.get("audit") is False and grade.get("compiled") is not False or any(m in text for m in POLICY):
        return None
    if grade.get("stage") == "compile" or grade.get("compiled") is False:
        return "compile"
    if any(m in text for m in RUNTIME):
        return "runtime"
    if any(m in text for m in NUMERIC):
        return "numeric"
    head = failure_text(grade)
    if "dslcompileerror" in text or "mlirerror" in text or EXCEPTION.search(head):
        return "compile"
    return None


def classify(grade: dict) -> tuple[str, str] | None:
    """(mode, kind) of a final grade: ("B", "pass") in the speedup range, ("R", kind) for a classified failure."""
    if passed(grade):
        s = grade.get("speedup")
        if isinstance(s, (int, float)) and B_RANGE[0] <= s <= B_RANGE[1]:
            return "B", "pass"
        return None
    kind = failure_kind(grade)
    return ("R", kind) if kind else None


def agrees(mode: str, kind: str, grade: dict | None) -> bool:
    """A re-grade agrees when a B seed is still correct, audit-clean and in range, and an R seed fails the same way."""
    if not grade:
        return False
    return classify(grade) == (mode, kind)


def compact(grade: dict) -> dict:
    keep = ("compiled", "correct", "audit", "speedup", "stage", "status", "score", "grader_s")
    out = {k: grade.get(k) for k in keep if k in grade}
    out["summary"] = str(grade.get("summary") or "")[:600]
    return out


def jobs_by_run(chunk_logs: dict[str, Path] = CHUNK_LOGS) -> list[tuple[str, str]]:
    out = []
    for run, path in chunk_logs.items():
        for line in path.read_text().splitlines():
            m = re.search(r"submitted (\d+) .*\brun=(\S+)", line)
            if m and m.group(2) == run:
                out.append((run, m.group(1)))
    return out


def train_labels(path: Path = POOL / "train.jsonl") -> dict[str, dict]:
    return {row["label"]["task_id"]: row for row in map(json.loads, path.read_text().splitlines())}


def held_out(pool: Path = POOL) -> set[str]:
    out = set()
    for name in ("val.jsonl", "val_unseen.jsonl"):
        out |= {json.loads(line)["label"]["task_id"] for line in (pool / name).read_text().splitlines()}
    return out


def scan_job(run: str, job: str, train: set[str], logs: Path = LOGS) -> tuple[list[dict], Counter]:
    stats: Counter = Counter()
    path = logs / f"hip-cc-rl-{job}" / "episodes.jsonl"
    if not path.is_file():
        stats["missing_job"] += 1
        return [], stats
    out = []
    for line in path.read_text().splitlines():
        try:
            rec = json.loads(line)
        except ValueError:
            stats["bad_line"] += 1
            continue
        if rec.get("eval"):
            stats["eval"] += 1
            continue
        grade = rec.get("grade_reply")
        if not isinstance(grade, dict):
            stats["no_grade"] += 1
            continue
        if rec.get("task_id") not in train:
            stats["not_train"] += 1
            continue
        verdict = classify(grade)
        if verdict is None:
            stats["passed_out_of_range" if passed(grade) else "failed_unclassified"] += 1
            continue
        code_path = Path(rec.get("log_dir") or "/nonexistent") / "kernel.bundle"
        try:
            code = code_path.read_bytes()
        except OSError:
            stats["no_kernel"] += 1
            continue
        if not code.strip() or len(code) > BUNDLE_LIMIT:
            stats["bad_kernel"] += 1
            continue
        mode, kind = verdict
        stats[f"{mode}:{kind}"] += 1
        out.append({"task_id": rec["task_id"], "mode": mode, "kind": kind, "run": run, "job": job,
                    "episode": rec.get("episode"), "log_dir": rec.get("log_dir"), "code_path": str(code_path),
                    "code_sha": hashlib.sha256(code).hexdigest()[:16], "original": compact(grade)})
    return out, stats


def _rank(*parts: str) -> str:
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


def select(cands: list[dict], per_task: int = PER_TASK, reserve: int = 2) -> list[dict]:
    """Per (task, mode), a ranked list of distinct-code candidates: the first ``per_task`` are primaries, the next
    ``reserve`` replace primaries whose re-grade disagrees. Different jobs come first; for R each pick takes the
    kind with the fewest picks so far overall (ties to the globally rarest kind)."""
    by_key: dict[tuple[str, str], dict[str, dict]] = defaultdict(dict)
    for c in sorted(cands, key=lambda c: (c["job"], c["episode"] or "")):
        by_key[(c["task_id"], c["mode"])].setdefault(c["code_sha"], c)
    avail = Counter(c["kind"] for (_, mode), group in by_key.items() if mode == "R" for c in group.values())
    picked: Counter = Counter()
    out = []
    for (task, mode) in sorted(by_key, key=lambda k: _rank(*k)):
        pool = sorted(by_key[(task, mode)].values(), key=lambda c: _rank(c["code_sha"], c["job"]))
        order, jobs = [], set()
        while pool and len(order) < per_task + reserve:
            fresh = [c for c in pool if c["job"] not in jobs] or pool
            if mode == "R":
                kinds = {c["kind"] for c in fresh}
                kind = min(kinds, key=lambda k: (picked[k], avail[k], k))
                fresh = [c for c in fresh if c["kind"] == kind]
            choice = fresh[0]
            pool.remove(choice)
            jobs.add(choice["job"])
            if len(order) < per_task:
                picked[choice["kind"]] += 1
            order.append(choice)
        for i, c in enumerate(order):
            out.append({**c, "rank": i, "primary": i < per_task,
                        "seed_id": f"{task}@{mode}-{c['code_sha'][:8]}"})
    return out


def grade_payload(seed: dict, task_version: str, code: str) -> dict:
    return {"episode": f"seed-regrade-{seed['seed_id'].rsplit('/', 1)[-1]}", "task_id": seed["task_id"],
            "task_version": task_version, "code": code}


def grade_once(client, payload: dict, backoff=GRADE_BACKOFF_S, sleep=time.sleep) -> tuple[dict | None, list[dict]]:
    """GradeQueue.grade, synchronous: retry an infra failure with backoff, stop on a reply with a score or a 4xx."""
    attempts = []
    for attempt in range(len(backoff) + 1):
        result = client.call("POST", "/grade", payload, timeout=GRADE_ATTEMPT_S, terminal_timeout=True)
        attempts.append({"kind": result.kind, "status": result.status, "error": result.error,
                         "s": round(result.seconds, 2)})
        if result.kind == "ok" and isinstance((result.body or {}).get("score"), (int, float)):
            return result.body, attempts
        if result.kind == "rejected" or attempt == len(backoff):
            break
        sleep(backoff[attempt])
    return None, attempts


def health(url_file: Path, token_file: Path) -> dict:
    from hip_grader_client import GraderClient  # noqa: PLC0415

    result = GraderClient(str(url_file), str(token_file), pool_size=1).call("GET", "/health", timeout=20)
    return {"kind": result.kind, "status": result.status, "body": result.body if result.kind == "ok" else None}


def regrade(out: Path, labels: dict[str, dict], reserve: bool, concurrency: int, url_file: Path,
            token_file: Path, limit: int | None = None) -> None:
    from hip_grader_client import GraderClient  # noqa: PLC0415

    selected = read_jsonl(out / "selected.jsonl")
    log = out / "regrade.jsonl"
    done = {r["seed_id"] for r in read_jsonl(log) if r.get("regrade") is not None}
    if reserve:
        agreed = Counter((r["task_id"], r["mode"]) for r in read_jsonl(log) if r.get("agree"))
        tried = {r["seed_id"] for r in read_jsonl(log)}
        todo, want = [], {}
        for s in sorted(selected, key=lambda s: s["rank"]):
            key = (s["task_id"], s["mode"])
            if s["primary"] or s["seed_id"] in tried:
                continue
            want.setdefault(key, PER_TASK - agreed[key])
            if want[key] > 0:
                todo.append(s)
                want[key] -= 1
    else:
        todo = [s for s in selected if s["primary"] and s["seed_id"] not in done]
    todo = todo[:limit] if limit else todo
    print(f"regrade: {len(todo)} to grade ({'reserve' if reserve else 'primary'}), concurrency {concurrency}",
          flush=True)
    client = GraderClient(str(url_file), str(token_file), pool_size=concurrency)
    lock = threading.Lock()
    counts: Counter = Counter()
    started = time.time()

    def one(seed: dict) -> None:
        code = Path(seed["code_path"]).read_text()
        payload = grade_payload(seed, labels[seed["task_id"]]["label"]["task_version"], code)
        t0 = time.time()
        grade, attempts = grade_once(client, payload)
        row = {**seed, "regrade": compact(grade) if grade else None, "regrade_kind":
               (classify(grade) or (None, None))[1] if grade else None,
               "agree": agrees(seed["mode"], seed["kind"], grade), "attempts": attempts,
               "wall_s": round(time.time() - t0, 1), "t": round(time.time(), 1)}
        with lock:
            with log.open("a") as f:
                f.write(json.dumps(row) + "\n")
            counts["graded" if grade else "unavailable"] += 1
            counts["agree"] += bool(row["agree"])
            n = counts["graded"] + counts["unavailable"]
            if n % 50 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)} {dict(counts)} {time.time() - started:.0f}s", flush=True)

    with concurrent.futures.ThreadPoolExecutor(concurrency) as pool:
        list(pool.map(one, todo))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.is_file() else []


def final_seeds(rows: list[dict], per_task: int = PER_TASK) -> list[dict]:
    """The agreeing re-grades, at most ``per_task`` per (task, mode) in rank order; the last grade of a seed counts."""
    last = {}
    for r in rows:
        if r.get("regrade") is not None:
            last[r["seed_id"]] = r
    out, count = [], Counter()
    for r in sorted(last.values(), key=lambda r: (r["task_id"], r["mode"], r["rank"])):
        key = (r["task_id"], r["mode"])
        if r["agree"] and count[key] < per_task:
            count[key] += 1
            out.append(r)
    return out


def repeat_counts(n: int, target: int) -> list[int]:
    """How often each of ``n`` rows appears so that they fill ``target`` rows as evenly as possible."""
    if n == 0:
        return []
    base, extra = divmod(target, n)
    return [base + (i < extra) for i in range(n)]


def mix_targets(n_a: int, shares: dict[str, float] = SHARES) -> dict[str, int]:
    """Rows per mode for ``n_a`` A rows; R is split equally between the three kinds."""
    total = n_a / shares["A"]
    r = round(total * shares["R"])
    per_kind = repeat_counts(len(KINDS), r)
    return {"A": n_a, "B": round(total * shares["B"]), **{f"R:{k}": per_kind[i] for i, k in enumerate(KINDS)}}


def thin(seeds: list[dict], target: int) -> list[dict]:
    """At most ``target`` seeds, keeping one per task before a second one."""
    if len(seeds) <= target:
        return seeds
    first, second, seen = [], [], set()
    for s in sorted(seeds, key=lambda s: _rank(s["seed_id"])):
        (second if s["task_id"] in seen else first).append(s)
        seen.add(s["task_id"])
    return (first + second)[:target]


def seed_label(row: dict, seed: dict, workspace: Path) -> dict:
    label = dict(row["label"])
    label.update(workspace_dir=str(workspace), implemented=True, pipeline=seed["mode"], seed_id=seed["seed_id"],
                 seed_mode=MODES[seed["mode"]], seed_kind=seed["kind"],
                 seed_source={"run": seed["run"], "job": seed["job"], "episode": seed["episode"]})
    return {"prompt": row["prompt"], "label": label}


def build_mix(labels: dict[str, dict], seeds: list[dict], workspaces: dict[str, Path], max_a_copies: int = 3,
              rng_seed: int = 0) -> tuple[list[dict], dict]:
    """A rows (every training task, ``k`` copies) plus seed rows duplicated to the 60/25/15 shares. ``k`` is the
    smallest copy count at which every seed fits; past ``max_a_copies`` the seeds are thinned instead."""
    groups = {"B": [s for s in seeds if s["mode"] == "B"],
              **{f"R:{k}": [s for s in seeds if s["mode"] == "R" and s["kind"] == k] for k in KINDS}}
    k = 1
    while k < max_a_copies and any(len(g) > mix_targets(len(labels) * k)[name] for name, g in groups.items()):
        k += 1
    targets = mix_targets(len(labels) * k)
    rows = [row for _ in range(k) for row in labels.values()]
    report = {"a_copies": k, "targets": targets, "rows": {"A": len(rows)}, "seeds_used": {}, "seeds_available": {}}
    for name, group in groups.items():
        used = thin(group, targets[name])
        report["seeds_available"][name] = len(group)
        report["seeds_used"][name] = len(used)
        used = sorted(used, key=lambda s: _rank(s["seed_id"]))
        n = 0
        for seed, times in zip(used, repeat_counts(len(used), targets[name]) if used else [], strict=True):
            row = seed_label(labels[seed["task_id"]], seed, workspaces[seed["seed_id"]])
            rows.extend([row] * times)
            n += times
        report["rows"][name] = n
    random.Random(rng_seed).shuffle(rows)
    total = len(rows)
    report["total"] = total
    report["shares"] = {name: round(n / total, 4) for name, n in report["rows"].items()} if total else {}
    report["tasks"] = {"A": len(labels), "B": len({s["task_id"] for s in groups["B"]}),
                       "R": len({s["task_id"] for s in seeds if s["mode"] == "R"})}
    return rows, report


def cmd_scan(args) -> None:
    labels = train_labels(Path(args.train))
    leaked = set(labels) & held_out(Path(args.train).parent)
    if leaked:
        raise SystemExit(f"train.jsonl shares {len(leaked)} tasks with val/val_unseen")
    jobs = jobs_by_run()
    cands, stats = [], Counter()
    for run, job in jobs:
        found, s = scan_job(run, job, set(labels))
        cands += found
        stats.update(s)
        print(f"{run} {job}: {len(found)} candidates {dict(s)}", flush=True)
    write_jsonl(args.out / "candidates.jsonl", cands)
    summary = {"jobs": len(jobs), "stats": dict(stats), "by_mode_kind": dict(Counter(f"{c['mode']}:{c['kind']}"
                                                                                       for c in cands)),
               "tasks": {m: len({c["task_id"] for c in cands if c["mode"] == m}) for m in MODES}}
    (args.out / "scan.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


def cmd_select(args) -> None:
    selected = select(read_jsonl(args.out / "candidates.jsonl"), args.per_task, args.reserve_depth)
    write_jsonl(args.out / "selected.jsonl", selected)
    primary = [s for s in selected if s["primary"]]
    summary = {"primary": dict(Counter(f"{s['mode']}:{s['kind']}" for s in primary)),
               "reserve": dict(Counter(f"{s['mode']}:{s['kind']}" for s in selected if not s["primary"])),
               "tasks": {m: len({s["task_id"] for s in primary if s["mode"] == m}) for m in MODES},
               "distinct_jobs_share": round(sum(1 for key, g in _groups(primary).items()
                                                if len({s['job'] for s in g}) == len(g)) / max(1, len(_groups(primary))), 3)}
    (args.out / "select.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


def _groups(rows: list[dict]) -> dict:
    out = defaultdict(list)
    for r in rows:
        out[(r["task_id"], r["mode"])].append(r)
    return out


def cmd_regrade(args) -> None:
    h = health(Path(args.url_file), Path(args.token_file))
    if h["kind"] != "ok" or not (h["body"] or {}).get("ok"):
        raise SystemExit(f"graders not healthy: {h['kind']} {h['status']}")
    print(f"graders: {h['body'].get('healthy')}/{h['body'].get('workers')} healthy", flush=True)
    regrade(args.out, train_labels(Path(args.train)), args.reserve, args.concurrency, Path(args.url_file),
            Path(args.token_file), args.limit)


def cmd_finalize(args) -> None:
    labels = train_labels(Path(args.train))
    rows = read_jsonl(args.out / "regrade.jsonl")
    graded = {r["seed_id"]: r for r in rows if r.get("regrade") is not None}
    seeds = final_seeds(rows, args.per_task)
    version = {row["label"]["task_version"] for row in labels.values()}
    if len(version) != 1:
        raise SystemExit(f"train.jsonl mixes task versions {sorted(version)}")
    root = Path(args.workspaces) / f"flydsl-seeds-{version.pop()}"
    from cc_workspace import render_flydsl_seed_workspace  # noqa: PLC0415

    from cc_workspace import IsolationError  # noqa: PLC0415

    workspaces, render_failed = {}, []
    for s in seeds:
        base = Path(labels[s["task_id"]]["label"]["workspace_dir"])
        ws = root / f"{s['task_id'].replace('/', '__')}__{s['mode']}-{s['code_sha'][:8]}"
        try:
            if not ws.exists():
                render_flydsl_seed_workspace(base, ws, Path(s["code_path"]).read_text(), MODES[s["mode"]],
                                             s["seed_id"])
        except (IsolationError, ValueError) as exc:
            render_failed.append({"seed_id": s["seed_id"], "error": str(exc)[:200]})
            continue
        workspaces[s["seed_id"]] = ws
        s["workspace_dir"] = str(ws)
    seeds = [s for s in seeds if s["seed_id"] in workspaces]
    write_jsonl(args.out / "seeds.jsonl", [
        {"seed_id": s["seed_id"], "task_id": s["task_id"], "mode": s["mode"], "kind": s["kind"],
         "source": {"run": s["run"], "job": s["job"], "episode": s["episode"], "log_dir": s["log_dir"]},
         "code_path": s["code_path"], "code_sha": s["code_sha"], "workspace_dir": s["workspace_dir"],
         "original": s["original"], "regrade": s["regrade"]} for s in seeds])
    mix, report = build_mix(labels, seeds, workspaces, args.max_a_copies)
    write_jsonl(Path(args.mix), mix)
    grader_s = sum(float((r.get("regrade") or {}).get("grader_s") or 0) for r in rows)
    before = Counter(f"{r['mode']}:{r['kind']}" for r in graded.values())
    report.update({
        "regraded": len(graded), "regrade_rows": len(rows),
        "unavailable": len({r["seed_id"] for r in rows} - set(graded)),
        "agree": sum(r["agree"] for r in graded.values()),
        "agreement_rate": round(sum(r["agree"] for r in graded.values()) / max(1, len(graded)), 4),
        "agreement_by_mode_kind": {k: round(sum(r["agree"] for r in graded.values()
                                                if f"{r['mode']}:{r['kind']}" == k) / n, 4)
                                   for k, n in before.items()},
        "regraded_by_mode_kind": dict(before),
        "disagree_as": dict(Counter(f"{r['mode']}:{r['kind']}->{r.get('regrade_kind')}"
                                    for r in graded.values() if not r["agree"])),
        "seeds_by_mode_kind": dict(Counter(f"{s['mode']}:{s['kind']}" for s in seeds)),
        "grader_s": round(grader_s, 1), "grader_wall_s_sum": round(sum(r.get("wall_s") or 0 for r in rows), 1),
        "render_failed": render_failed, "workspaces": str(root), "mix": str(args.mix)})
    (args.out / "finalize.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


def write_jsonl(path: Path, rows: list[dict]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tmp.rename(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("scan", "select", "regrade", "finalize"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train", default=str(POOL / "train.jsonl"))
    parser.add_argument("--mix", default=str(POOL / "train-mix.jsonl"))
    parser.add_argument("--workspaces", default=str(WORKSPACES))
    parser.add_argument("--per-task", type=int, default=PER_TASK)
    parser.add_argument("--reserve-depth", type=int, default=2)
    parser.add_argument("--reserve", action="store_true", help="regrade reserves for (task, mode) short of seeds")
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-a-copies", type=int, default=3)
    parser.add_argument("--url-file", default=str(GRADER_URL_FILE))
    parser.add_argument("--token-file", default=str(GRADER_TOKEN_FILE))
    args = parser.parse_args()
    if args.concurrency > 32:
        parser.error("keep --concurrency at 32 or below")
    if Path(args.mix).resolve() == Path(args.train).resolve():
        parser.error("--mix must not overwrite the training file")
    args.out.mkdir(parents=True, exist_ok=True)
    {"scan": cmd_scan, "select": cmd_select, "regrade": cmd_regrade, "finalize": cmd_finalize}[args.command](args)


if __name__ == "__main__":
    main()
