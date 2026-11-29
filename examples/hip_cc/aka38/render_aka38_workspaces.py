"""Render the aka38 package into agent workspaces and write the Miles eval jsonl.

Tasks whose PyTorch baseline failed the sanity check (``check_baselines.py`` output) are left out.
Run in the Miles image (PyYAML, AKA):

    python3 render_aka38_workspaces.py --check rl-main/aka38/check-582955.jsonl --out rl-main/data/aka38.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cc_workspace import render_workspace  # noqa: E402

DATA = Path("/shared_inference/yuankach/glm53/datasets/hip")
VERSION = "7b8b1ca2084f167a"
SPLIT = "aka38-t2h"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", required=True, help="check_baselines.py jsonl")
    parser.add_argument("--out", required=True)
    parser.add_argument("--workspaces", default=str(DATA / "t2h" / "workspaces" / SPLIT))
    args = parser.parse_args()

    package = DATA / "t2h-aka38" / f"t2h-{VERSION}.tar.gz"
    index = [json.loads(line) for line in (DATA / "t2h-aka38" / f"index-{VERSION}.jsonl").open()]
    checks = {}
    for line in Path(args.check).open():
        row = json.loads(line)
        checks[row["name"]] = row.get("ok") is True
    rows, skipped = [], []
    for task in index:
        name = task["task_id"].rsplit("/", 1)[-1]
        if not checks.get(name):
            skipped.append(task["task_id"])
            continue
        workspace = Path(args.workspaces) / name
        if not workspace.exists():
            render_workspace(package, task["task_id"], workspace, task_version=VERSION, split=SPLIT)
        rows.append({"prompt": task["task_id"], "label": {"task_id": task["task_id"], "split": SPLIT, "source": "aka",
                                                          "task_version": VERSION, "workspace_dir": str(workspace)}})
    Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"wrote {len(rows)} rows to {args.out}; left out (baseline check failed): {skipped}")


if __name__ == "__main__":
    main()
