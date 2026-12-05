"""Render the training-root packages into agent workspaces and write the rollout jsonl (one row per task).

    python3 render_train_workspaces.py --root <flydsl-train root> --out sweep.jsonl [--check qual.jsonl]

Tasks that failed qualification on the aka_flydsl executor (``{"task_id", "ok"}`` rows) are left out and listed.
Rows carry ``pipeline`` (A, A2, A3 or B; the reward's s0) and ``implemented`` (B starts from its seed).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

DATA = Path("/shared_inference/yuankach/glm53/datasets/flydsl")
SPLIT = "flydsl-train"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--check", help="qualification jsonl ({task_id, ok} rows)")
    parser.add_argument("--unqualified", action="store_true", help="render every task (dry runs only)")
    parser.add_argument("--workspaces")
    args = parser.parse_args()
    if not args.check and not args.unqualified:
        parser.error("pass --check (qualified tasks) or --unqualified (dry run)")
    root = Path(args.root).resolve()
    os.environ["CC_AKA_T2F_ROOT"] = str(root)
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from cc_workspace import render_flydsl_v2_workspace  # noqa: PLC0415

    version = (root / "AKA_COMMIT").read_text().strip()
    workspaces = Path(args.workspaces or DATA / "workspaces" / f"{SPLIT}-{version}")
    checks = {}
    if args.check:
        for line in open(args.check):
            row = json.loads(line)
            checks[row["task_id"]] = row.get("ok") is True
    rows, skipped = [], []
    for line in open(root / "index.jsonl"):
        meta = json.loads(line)
        task_id = meta["task_id"]
        if args.check and not checks.get(task_id):
            skipped.append(task_id)
            continue
        workspace = workspaces / task_id.replace("/", "__")
        if not workspace.exists():
            render_flydsl_v2_workspace(task_id, workspace, task_version=version)
        rows.append({"prompt": task_id, "label": {
            "task_id": task_id, "split": SPLIT, "source": "gemm" if meta["source_task_id"] is None else "train_v3",
            "source_task_id": meta["source_task_id"], "task_version": version, "workspace_dir": str(workspace),
            "language": "flydsl", "operator": task_id.split("/")[1], "implemented": meta["implemented"],
            "pipeline": meta["pipeline"], "difficulty": meta["difficulty"], "family": meta["family"],
            "bound": meta["bound"], "mfma50": meta["mfma50"], "world_size": 1, "qualified": bool(args.check)}})
    Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"wrote {len(rows)} rows to {args.out}; left out {len(skipped)} not qualified")


if __name__ == "__main__":
    main()
