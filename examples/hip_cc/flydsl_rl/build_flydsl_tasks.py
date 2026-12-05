"""Turn train_v3 rows into AKA schema-v2 torch2flydsl packages under one task root (retrain plan item 13, D14).

    python3 build_flydsl_tasks.py --scan scan.jsonl --select pool.txt --root <out>/flydsl-train-<v>
                                  [--extra gemm_tasks_dir]

Each package holds the row's ``reference`` as ``model.py``, the generic ``test_kernel_harness.py`` with this task's
cases, a starter ``kernel.py`` (a stub exposing ``flydsl_module_fn``, or the B seed renamed to it) and the AKA
runner scripts, unchanged. A and A2/A3 rows are timed against the PyTorch model (``baseline.kind: provided``); B
rows against their seed (``initial_candidate``), so the B reward's s0 = 1 means "as fast as the seed".

Cases: the default shapes with seeds 42 (correctness + performance) and 43 (correctness), plus the old sandbox
grader's perturbed shape constants with seed 1 (correctness) when the reference runs there. The root gets an
``AKA_COMMIT`` holding a content hash; it is the ``task_version`` every grade request carries.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import shutil
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "template"
DATA = Path("/shared_inference/yuankach/glm53/datasets/flydsl")
TRAIN = DATA / "converted/datasets/rl/train_v3.jsonl"
PERTURB = {"batch_size": 7, "height": 130, "width": 251, "depth": 11, "seq_len": 123, "seq_length": 123}
COMMON = ("task_runtime.py", "scripts/candidate_checks.py", "scripts/replay_checks.py", "scripts/reference_support.py",
          "scripts/model_control_support.py", "scripts/evaluate.py", "scripts/reference_controls.py")
ATOL = RTOL = 1e-2
ENTRY = "flydsl_module_fn"

ACTIONS = '''"""Explicit model/production baseline and candidate action bindings."""
PERFORMANCE_IDS = {perf!r}
EXPECTED_CASES = {cases!r}

def select_role(h, role, provided):
    h.ARENA_PROVIDED_BASELINE = provided
    if h.SHAPES != EXPECTED_CASES:
        raise ValueError("Harness case definitions disagree with protected manifest")

def check(h):
    from scripts.candidate_checks import audit_candidate_calls
    with audit_candidate_calls(h) as observed:
        if h.run_correctness(verbose=True) is not True:
            raise RuntimeError("Correctness/output-contract check failed")
    return sorted(observed)

def performance(h):
    return h.arena_benchmark(warmup=10, iters=100, verbose=True)
'''


def task_name(label: dict, family: str) -> str:
    pipeline, uid = label["task_id"].split("::", 1)
    return f"torch2flydsl/t_{pipeline.lower()}_{family}_{re.sub(r'[^0-9A-Za-z]', '', uid)[:16]}"


def module_fn_args(reference: str) -> str | None:
    tree = ast.parse(reference)
    fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "module_fn"), None)
    model = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Model"), None)
    forward = model and next((n for n in model.body if isinstance(n, ast.FunctionDef) and n.name == "forward"), None)
    if fn is None or forward is None or "fn" not in [a.arg for a in forward.args.args + forward.args.kwonlyargs]:
        return None
    args = fn.args
    defaults = args.defaults + [d for d in args.kw_defaults if d is not None]
    if not all(isinstance(d, ast.Constant) or (isinstance(d, ast.UnaryOp) and isinstance(d.operand, ast.Constant))
               for d in defaults):
        return "*args, **kwargs"
    for a in args.posonlyargs + args.args + args.kwonlyargs + [x for x in (args.vararg, args.kwarg) if x]:
        a.annotation = None
    return ast.unparse(args)


def stub(reference: str) -> str:
    args = module_fn_args(reference)
    return ('"""FlyDSL implementation of ``module_fn`` from ``reference/model.py``."""\n\n\n'
            f"def {ENTRY}({args}):\n"
            f'    raise NotImplementedError("Implement {ENTRY} in FlyDSL.")\n')


def seed_kernel(seed: str) -> str:
    return re.sub(r"\bmodule_fn\b", ENTRY, seed)


def shapes(scan: dict, extra: list[dict] | None = None) -> list[dict]:
    rows = [{"name": "default_s42", "seed": 42, "overrides": {}, "perf": True},
            {"name": "default_s43", "seed": 43, "overrides": {}, "perf": False}]
    if scan.get("perturb_ok"):
        rows.append({"name": "perturbed_s1", "seed": 1,
                     "overrides": {k: PERTURB[k] for k in scan["perturb_consts"]}, "perf": False})
    return rows + (extra or [])


def source_block(prompt: str, kind: str) -> str:
    match = re.search(rf"{kind} implementation:\n(```[a-z+]*\n.*?\n```)", prompt, re.S)
    return match.group(1) if match else ""


def readme(name: str, label: dict, prompt: str) -> str:
    pipeline = label["pipeline"]
    rule = ("Support every input shape the reference supports; never hardcode the example dimensions. Correctness "
            "runs `get_inputs()` from `reference/model.py` with several seeds and with its shape constants changed.")
    if pipeline == "B":
        body = ("Optimize the FlyDSL kernel in `solution/kernel.py` for MI355X without changing its results. Keep "
                f"the `{ENTRY}` signature (it matches `module_fn` in `reference/model.py`). Performance is timed "
                "at the default shapes against this starting kernel.")
    else:
        body = (f"Implement `module_fn` from `reference/model.py` as a FlyDSL kernel. The entry point is `{ENTRY}` "
                "in `solution/kernel.py`, with the same signature and semantics as `module_fn`. Performance is timed "
                "at the default shapes against the PyTorch model.")
        for kind, lang in (("HIP", "A2"), ("Triton", "A3")):
            block = source_block(prompt, kind) if pipeline == lang else ""
            if block:
                body += (f"\n\nA verified {kind} implementation of the same reference follows; reuse its "
                         f"decomposition where FlyDSL can express it.\n\n{block}")
    return f"# {name.split('/')[-1]}: torch2flydsl training task\n\n{body}\n\n{rule}\n"


def config(label: dict, timeout_s: int = 1800) -> str:
    implemented = label["pipeline"] == "B"
    candidate = {"language": "flydsl", "initial_state": "implemented" if implemented else "unimplemented",
                 "editable": ["kernel.py"],
                 "entrypoints": [{"file": "kernel.py", "kind": "function", "symbol": ENTRY}]}
    if implemented:
        candidate["initial_language"] = "flydsl"
        baseline = {"kind": "initial_candidate", "correctness_policy": "required", "language": "flydsl"}
    else:
        baseline = {"kind": "provided", "correctness_policy": "required", "source_files": ["model.py"]}
    cfg = {"schema_version": 2,
           "description": "Implement or optimize module_fn in FlyDSL, preserving its inputs, outputs and numerics.",
           "instructions": ["README.md"], "candidate": candidate, "baseline": baseline,
           "evaluation": {"runner": ["python3", "scripts/evaluate.py"], "workloads": "cases.json",
                          "timeout_s": timeout_s}}
    return yaml.safe_dump(cfg, sort_keys=False)


def write_package(root: Path, name: str, files: dict[str, str]) -> None:
    pkg = root / "tasks" / name
    if pkg.exists():
        shutil.rmtree(pkg)
    for rel in COMMON:
        dest = pkg / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(TEMPLATE / rel, dest)
    for rel, text in files.items():
        dest = pkg / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text, encoding="utf-8")


def package_files(label: dict, model: str, kernel: str, readme_text: str, cases: list[dict],
                  atol: float = ATOL, rtol: float = RTOL) -> dict[str, str]:
    manifest = {"cases": [{"test_case_id": f"case_{i:04d}",
                           "params": {"name": c["name"], "seed": c["seed"], **c["overrides"]},
                           "checks": ["correctness", "performance"] if c["perf"] else ["correctness"]}
                          for i, c in enumerate(cases)]}
    perf_ids = [f"case_{i:04d}" for i, c in enumerate(cases) if c["perf"]]
    harness = ((TEMPLATE / "test_kernel_harness.py").read_text()
               .replace("__SHAPES__", repr(cases)).replace("__ATOL__", repr(atol)).replace("__RTOL__", repr(rtol)))
    return {"config.yaml": config(label), "model.py": model, "kernel.py": kernel, "README.md": readme_text,
            "cases.json": json.dumps(manifest, indent=2) + "\n", "test_kernel_harness.py": harness,
            "scripts/task_actions.py": ACTIONS.format(perf={f"test_case_{i}": c for i, c in enumerate(perf_ids)},
                                                      cases=cases)}


def root_version(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted((root / "tasks").rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            digest.update(path.relative_to(root).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()[:12]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default=str(TRAIN))
    parser.add_argument("--scan", required=True)
    parser.add_argument("--select", required=True, help="file of train_v3 task_ids to build")
    parser.add_argument("--root", required=True)
    parser.add_argument("--extra", help="directory of pre-built packages (gemm dtype tasks) to copy in")
    args = parser.parse_args()
    root = Path(args.root)
    wanted = {x.strip() for x in open(args.select) if x.strip()}
    scans = {r["task_id"]: r for r in map(json.loads, open(args.scan)) if r["task_id"] in wanted}
    index, skipped = [], {}
    for line in open(args.train):
        row = json.loads(line)
        label = row["label"]
        if label["task_id"] not in wanted:
            continue
        scan = scans[label["task_id"]]
        reference = label["reference"]
        if module_fn_args(reference) is None:
            skipped[label["task_id"]] = "no module_fn or Model.forward(fn=)"
            continue
        if label["pipeline"] == "B" and not label.get("seed_code"):
            skipped[label["task_id"]] = "B row without seed"
            continue
        name = task_name(label, scan.get("family") or "other")
        if any(r["task_id"] == name for r in index):
            raise SystemExit(f"task name collision: {name}")
        prompt = next(m["content"] for m in row["prompt"] if m["role"] == "user")
        kernel = seed_kernel(label["seed_code"]) if label["pipeline"] == "B" else stub(reference)
        write_package(root, name, package_files(label, reference, kernel, readme(name, label, prompt),
                                                shapes(scan)))
        index.append({"task_id": name, "source_task_id": label["task_id"], "pipeline": label["pipeline"],
                      "difficulty": scan.get("difficulty"), "family": scan.get("family"),
                      "bound": scan.get("bound"), "tsol_us": scan.get("tsol_us"), "mfma50": scan.get("mfma50"),
                      "implemented": label["pipeline"] == "B", "perturbed_case": bool(scan.get("perturb_ok"))})
    if args.extra:
        for pkg in sorted(Path(args.extra).glob("tasks/torch2flydsl/*")):
            dest = root / "tasks" / "torch2flydsl" / pkg.name
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(pkg, dest)
        index += [json.loads(x) for x in open(Path(args.extra) / "index.jsonl")]
    version = root_version(root)
    (root / "AKA_COMMIT").write_text(version + "\n")
    (root / "index.jsonl").write_text("".join(json.dumps(r) + "\n" for r in index))
    (root / "skipped.json").write_text(json.dumps(skipped, indent=1) + "\n")
    print(f"built {len(index)} packages under {root} (task_version {version}); skipped {len(skipped)}")


if __name__ == "__main__":
    main()
