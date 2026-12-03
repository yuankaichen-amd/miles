"""Render the 13 aka13 tasks (AKA schema-v2 torch2flydsl at 47c2658a) into agent workspaces and write the eval jsonl.

11 tasks start from an unimplemented stub (scored against their PyTorch model) and 2 from an implemented FlyDSL
kernel. Rows carry ``implemented`` so the gateway picks the right no-edit nudge per episode. Tasks that failed
qualification on the aka_flydsl executor (a jsonl of ``{"task_id", "ok"}`` rows) are left out. Light IO:

    CC_AKA_T2F_ROOT=.../aka-torch2flydsl-47c2658 python3 render_aka13_workspaces.py --check qual.jsonl --out aka13.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cc_workspace import AKA_T2F_ROOT, render_flydsl_v2_workspace  # noqa: E402

DATA = Path("/shared_inference/yuankach/glm53/datasets/flydsl")
SPLIT = "aka13-flydsl"
AKA13 = ("dynamic_mxfp8_quant", "fmoe_fp8_blockscale_g1u1", "fmoe_g1u1_tkw1", "gemm_a16wfp4", "gemm_a4w4",
         "gemm_a8wfp4", "gemm_afp4wfp4", "moe_2stage_generic", "rope_fwd", "rope_thd_fwd", "silu_and_mul_quant",
         "jagged_dense_bmm", "moe_sorting")


def task_ids() -> list[str]:
    return [f"torch2flydsl/{name}_kernel" for name in AKA13]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", help="qualification jsonl ({task_id, ok} rows)")
    parser.add_argument("--unqualified", action="store_true", help="render every task (dry runs only)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--workspaces", default=None)
    args = parser.parse_args()
    if not args.check and not args.unqualified:
        parser.error("pass --check (qualified tasks) or --unqualified (dry run)")
    version = (AKA_T2F_ROOT / "AKA_COMMIT").read_text().strip()
    workspaces = Path(args.workspaces or DATA / "workspaces" / f"{SPLIT}-{version}")
    checks = {}
    if args.check:
        for line in Path(args.check).open():
            row = json.loads(line)
            checks[row["task_id"]] = row.get("ok") is True
    rows, skipped = [], []
    for task_id in task_ids():
        if args.check and not checks.get(task_id):
            skipped.append(task_id)
            continue
        workspace = workspaces / task_id.replace("/", "__")
        if workspace.exists():
            config = (workspace / "config.yaml").read_text()
            implemented = "  initial_state: implemented\n" in config
        else:
            implemented = render_flydsl_v2_workspace(task_id, workspace, task_version=version)["implemented"]
        rows.append({"prompt": task_id, "label": {
            "task_id": task_id, "split": SPLIT, "source": "aka13", "task_version": version,
            "workspace_dir": str(workspace), "language": "flydsl", "operator": task_id.split("/")[1],
            "implemented": implemented, "world_size": 1, "qualified": bool(args.check)}})
    Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"wrote {len(rows)} rows to {args.out}; left out {len(skipped)} not qualified {skipped}")


if __name__ == "__main__":
    main()
