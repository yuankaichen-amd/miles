"""Render the pinned AKA schema-v3 FlyDSL tasks into agent workspaces and write the Miles eval jsonl.

Each workspace starts from the task's FlyDSL 0.3.2 baseline (AKA's implemented initial state). Scenarios whose
baseline failed qualification on MI355X (a jsonl of ``{"task_id", "ok"}`` rows) are left out; ``--unqualified``
renders every scenario for harness dry runs only. Multi-GPU scenarios are left out unless ``--multi-gpu`` is
given (the aka_flydsl executor schedules one GPU per request). Light IO, safe on a login node:

    CC_AKA_V3_ROOT=.../aka-flydsl-v3-755f8e17 python3 render_aka_v3_workspaces.py --check qual.jsonl --out aka-v3.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml  # noqa: E402

from cc_workspace import AKA_V3_ROOT, render_flydsl_workspace  # noqa: E402

DATA = Path("/shared_inference/yuankach/glm53/datasets/flydsl")
SPLIT = "aka-v3-flydsl"


def scenarios() -> list[tuple[str, dict]]:
    root = AKA_V3_ROOT / "tasks"
    out = []
    for task_file in sorted(root.glob("flydsl/*/*/*/task.yaml")):
        raw = yaml.safe_load(task_file.read_text())
        out.append((task_file.parent.relative_to(root).as_posix(), raw))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", help="baseline qualification jsonl ({task_id, ok} rows)")
    parser.add_argument("--unqualified", action="store_true", help="render every scenario (dry runs only)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--workspaces", default=None)
    parser.add_argument("--multi-gpu", action="store_true", help="also render world_size > 1 scenarios")
    args = parser.parse_args()
    if not args.check and not args.unqualified:
        parser.error("pass --check (qualified baselines) or --unqualified (dry run)")
    version = (AKA_V3_ROOT / "AKA_COMMIT").read_text().strip()[:12]
    workspaces = Path(args.workspaces or DATA / "workspaces" / f"{SPLIT}-{version}")
    checks = {}
    if args.check:
        for line in Path(args.check).open():
            row = json.loads(line)
            checks[row["task_id"]] = row.get("ok") is True
    rows, skipped, multi = [], [], []
    for task_id, raw in scenarios():
        world_size = int((raw.get("distributed") or {}).get("world_size", 1))
        if world_size > 1 and not args.multi_gpu:
            multi.append(task_id)
            continue
        if args.check and not checks.get(task_id):
            skipped.append(task_id)
            continue
        workspace = workspaces / task_id.replace("/", "__")
        if not workspace.exists():
            render_flydsl_workspace(task_id, workspace, task_version=version)
        _, category, operator, scenario = task_id.split("/")
        rows.append({"prompt": task_id, "label": {
            "task_id": task_id, "split": SPLIT, "source": "aka-v3", "task_version": version,
            "workspace_dir": str(workspace), "language": "flydsl", "category": category, "operator": operator,
            "scenario": scenario, "world_size": world_size, "qualified": bool(args.check)}})
    Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"wrote {len(rows)} rows to {args.out}; left out: {len(multi)} multi-GPU, "
          f"{len(skipped)} baseline not qualified {skipped}")


if __name__ == "__main__":
    main()
