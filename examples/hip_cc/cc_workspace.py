"""Agent workspaces for the HIP Claude Code rollouts (plan §1 "Workspace and prompt", §4.2, §6.4).

The task store tarball holds more than an agent may see (``t2h.json`` provenance, the
PyTorch baseline entry and, in task_version 6e0402dbba69efa9, a top-level ``hip_ref/``
directory with the dataset's reference HIP). This module is the only way rollout code turns
a task into a workspace, and it reads the tarball through an allowlist:

* only ``tasks/<split>/<source>/<name>/{task.yaml, workloads.json, reference.py}`` of the one
  requested task is extracted; ``hip_ref/``, ``t2h.json``, ``baseline/`` and the
  feasibility tarball are never opened;
* the rendered workspace is AKA's ``render_workspace`` output reduced to ``config.yaml``,
  ``README.md``, ``reference/reference.py``, ``solution/kernel.hip`` and an ``_aka_eval/``
  holding the shim and a contract summary without seeds;
* containers get the workspace through a tar stream into a tmpfs ``/workspace``; the only host
  mount is the episode's read-only socket directory at ``/fwd``, and ``check_docker_args``
  refuses any other bind, ``/shared_inference``, ``/home`` or a path naming
  ``hip_ref``/``feasibility``.
"""

from __future__ import annotations

import importlib
import io
import json
import os
import re
import shutil
import sys
import tarfile
import tempfile
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
AKA_ROOT = Path("/home/yuankach/hip-cc/AgentKernelArena")
AKA_V3_ROOT = Path(os.environ.get("CC_AKA_V3_ROOT",
                                  "/shared_inference/yuankach/glm53/datasets/flydsl/aka-flydsl-v3-755f8e17"))
BUNDLE_HEADER = "#aka-solution-bundle v1\n"
PACKAGE_FILES = ("task.yaml", "workloads.json", "reference.py")
FORBIDDEN_PATH = re.compile(r"hip_ref|feasibility", re.IGNORECASE)
WORKSPACE_FILES = ("config.yaml", "README.md", "reference/reference.py", "solution/kernel.hip",
                   "_aka_eval/__init__.py", "_aka_eval/evaluate.py", "_aka_eval/contract.json",
                   "_aka_eval/CANDIDATE.md")


class IsolationError(RuntimeError):
    pass


KB_POINTER = "Reference notes on HIP and MI355X are in `/kb` (read-only).\n\n"
FLYDSL_KB_POINTER = "Reference notes on FlyDSL 0.3.2 and MI355X are in `/kb` (read-only).\n\n"

def check_path_allowed(path: str | Path) -> None:
    """Every file rollout-side code opens from the task store goes through this."""
    if FORBIDDEN_PATH.search(str(path)):
        raise IsolationError(f"refusing to read {path}: hip_ref material is not for rollouts")


def check_docker_args(args: list[str], sock_root: str | None = None) -> None:
    """Containers may not bind host paths; tmpfs and named volumes only.

    The one exception is the episode's socket directory: a direct child of ``sock_root`` bound
    read-only at ``/fwd`` (it holds only the gateway and eval-proxy unix sockets).
    """
    flat = " ".join(args)
    for index, arg in enumerate(args):
        value = None
        if arg in ("-v", "--volume", "--mount"):
            value = args[index + 1] if index + 1 < len(args) else ""
        elif arg.startswith(("--volume=", "--mount=", "-v=")):
            value = arg.split("=", 1)[1]
        if value is None:
            continue
        source = value.split(":", 1)[0] if arg in ("-v", "--volume") or arg.startswith(("--volume=", "-v=")) else \
            next((p.split("=", 1)[1] for p in value.split(",") if p.startswith(("source=", "src="))), "")
        if sock_root and _is_socket_bind(value, sock_root):
            continue
        if source.startswith("/") or FORBIDDEN_PATH.search(source):
            raise IsolationError(f"host mount {source!r} is not allowed in rollout containers")
    if "--privileged" in args or "--volumes-from" in flat:
        raise IsolationError("privileged containers and --volumes-from are not allowed")
    if FORBIDDEN_PATH.search(flat) or any(root in flat for root in ("/shared_inference", "/shared_nfs")):
        raise IsolationError("docker arguments name a forbidden host path")


def _is_socket_bind(value: str, sock_root: str) -> bool:
    parts = value.split(":")
    if len(parts) != 3 or parts[1] != "/fwd" or parts[2] != "ro":
        return False
    source, root = Path(parts[0]), Path(sock_root)
    return source.is_absolute() and source.parent == root and ".." not in source.parts and \
        not FORBIDDEN_PATH.search(parts[0]) and not any(r in parts[0] for r in ("/shared_inference", "/shared_nfs",
                                                                                 "/home"))


def _task_member_prefix(names: list[str], task_id: str) -> str:
    _, source, name = task_id.split("/")
    suffix = f"/{source}/{name}/task.yaml"
    hits = [n for n in names if n.endswith(suffix) and "/tasks/" in n]
    if len(hits) != 1:
        raise IsolationError(f"{task_id}: expected one task.yaml in the package, found {len(hits)}")
    return hits[0][: -len("task.yaml")]


def extract_task(package: Path, task_id: str, dest: Path) -> Path:
    """Copy the allowlisted package files of one task into ``dest``."""
    check_path_allowed(package)
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(package) as tar:
        prefix = _task_member_prefix(tar.getnames(), task_id)
        for name in PACKAGE_FILES:
            member = tar.getmember(prefix + name)
            check_path_allowed(member.name)
            if not member.isfile():
                raise IsolationError(f"{member.name} is not a regular file")
            (dest / name).write_bytes(tar.extractfile(member).read())
    return dest


def _aka():
    sys.path.insert(0, str(HERE))
    from build_t2h_tasks import aka_validator  # noqa: PLC0415

    return aka_validator()


SHIM = '''"""python3 -m _aka_eval.evaluate candidate compile|correctness|performance|counters

The same as `aka-eval <action>`: compile builds solution/kernel.hip here for gfx950; the other
actions go to MI355X through the node's eval-proxy.
"""
import os
import sys

if len(sys.argv) != 3 or sys.argv[1] != "candidate":
    sys.exit("usage: python3 -m _aka_eval.evaluate candidate compile|correctness|performance|counters")
os.execv("/opt/cc/bin/aka-eval", ["aka-eval", sys.argv[2]])
'''


def render_workspace(package: Path, task_id: str, workspace: Path, *, task_version: str, split: str) -> list[str]:
    """Render the agent-visible workspace of one task; returns its files."""
    tc = _aka()
    if workspace.exists():
        raise IsolationError(f"{workspace} already exists")
    with tempfile.TemporaryDirectory(prefix="ccws-") as tmp:
        task_root = extract_task(package, task_id, Path(tmp) / "task")
        staged = Path(tmp) / "staged"
        shutil.copytree(task_root, staged)
        tc.render_workspace(task_root, staged, task_id=task_id, target_language="hip")
        contract = json.loads((staged / "_aka_eval/contract.json").read_text())
        for case in contract["cases"]:
            case.pop("seeds", None)
        contract.pop("baseline", None)
        config = (staged / "config.yaml").read_text()
        candidate_doc = (staged / "_aka_eval/CANDIDATE.md").read_text()
        workspace.mkdir(parents=True)
        files = {
            "config.yaml": config + f"t2h:\n  task_id: {task_id}\n  task_version: {task_version}\n  split: {split}\n"
                           "  editable: [solution/kernel.hip]\n  target_arch: gfx950\n",
            "README.md": _readme(task_id, (task_root / "task.yaml").read_text(), candidate_doc),
            "reference/reference.py": (task_root / "reference.py").read_text(),
            "solution/kernel.hip": (staged / "solution/kernel.hip").read_text(),
            "_aka_eval/__init__.py": "",
            "_aka_eval/evaluate.py": SHIM,
            "_aka_eval/contract.json": json.dumps(contract, indent=2) + "\n",
            "_aka_eval/CANDIDATE.md": candidate_doc,
        }
        for relative, text in files.items():
            path = workspace / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
    return sorted(files)


def solution_bundle(files: dict[str, str]) -> str:
    """One string for a multi-file solution (workspace-relative paths under solution/), the ``code`` the checks,
    the best-kernel tracker and the grader see. The same encoding is built in image/aka_eval.py."""
    body = {path[len("solution/"):]: text for path, text in sorted(files.items())
            if path.startswith("solution/") and "__pycache__" not in path.split("/")}
    return BUNDLE_HEADER + json.dumps({"entry": "kernel.py", "files": body}, sort_keys=True, indent=0)


def solution_code(files: dict[str, str], kernel_file: str) -> str | None:
    """The graded code of a collected workspace: the kernel file itself, or a bundle of solution/ when the
    entry is a Python module (FlyDSL solutions may span several files)."""
    if kernel_file not in files:
        return None
    return files[kernel_file] if kernel_file.endswith(".hip") else solution_bundle(files)


def _aka_v3():
    """AKA's v3 task_contract, imported under its own package name so it never shadows ``AKA_ROOT``'s ``src``."""
    name = "aka_v3_src"
    if name not in sys.modules:
        package = types.ModuleType(name)
        package.__path__ = [str(AKA_V3_ROOT / "src")]
        sys.modules[name] = package
    return importlib.import_module(f"{name}.task_contract")


def v3_task_dir(task_id: str) -> Path:
    """``flydsl/<category>/<op>/<scenario>`` under the pinned export's tasks/."""
    path = AKA_V3_ROOT / "tasks" / task_id
    check_path_allowed(path)
    if not (path / "task.yaml").is_file():
        raise IsolationError(f"{task_id}: no task.yaml under {AKA_V3_ROOT / 'tasks'}")
    return path


def render_flydsl_workspace(task_id: str, workspace: Path, *, task_version: str) -> list[str]:
    """Render a schema-v3 FlyDSL task: solution/ starts as a copy of the task's FlyDSL baseline (AKA's
    implemented initial state), and _aka_eval/ holds the shim instead of AKA's local evaluator."""
    tc = _aka_v3()
    if workspace.exists():
        raise IsolationError(f"{workspace} already exists")
    task_root = v3_task_dir(task_id)
    with tempfile.TemporaryDirectory(prefix="ccws-") as tmp:
        staged = Path(tmp) / "staged"
        shutil.copytree(task_root, staged, ignore=shutil.ignore_patterns("__pycache__"))
        tc.render_workspace(task_root, staged, task_id=task_id, target_language="flydsl")
        contract = json.loads((staged / "_aka_eval/contract.json").read_text())
        for case in contract["cases"]:
            case.pop("seeds", None)
        contract.pop("baseline", None)
        candidate_doc = (staged / "_aka_eval/CANDIDATE.md").read_text()
        solution = {p.relative_to(staged).as_posix(): p.read_text(encoding="utf-8")
                    for p in sorted((staged / "solution").rglob("*")) if p.is_file()}
        if "solution/kernel.py" not in solution:
            raise IsolationError(f"{task_id}: the rendered solution has no kernel.py entry")
        files = {
            "config.yaml": (staged / "config.yaml").read_text()
                           + f"cc:\n  task_id: {task_id}\n  task_version: {task_version}\n"
                             "  editable: [solution/]\n  target_arch: gfx950\n",
            "README.md": _flydsl_readme(task_id, (task_root / "task.yaml").read_text(), candidate_doc),
            "reference/reference.py": (task_root / "reference.py").read_text(),
            **solution,
            "_aka_eval/__init__.py": "",
            "_aka_eval/evaluate.py": SHIM.replace("compile builds solution/kernel.hip here for gfx950",
                                                  "compile imports and audits solution/ here"),
            "_aka_eval/contract.json": json.dumps(contract, indent=2) + "\n",
            "_aka_eval/CANDIDATE.md": candidate_doc,
        }
        workspace.mkdir(parents=True)
        for relative, text in files.items():
            path = workspace / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
    return sorted(files)


def _flydsl_readme(task_id: str, task_yaml: str, candidate_doc: str) -> str:
    import yaml  # noqa: PLC0415

    raw = yaml.safe_load(task_yaml)
    return (f"# {task_id}\n\n"
            "`solution/` holds a correct FlyDSL 0.3.2 implementation of `reference` in `reference/reference.py` "
            "(the production baseline). Make it faster on MI355X (gfx950) while matching the reference within the "
            "bound. `solution/kernel.py` is the entry point (`run`); every file under `solution/` is graded.\n\n"
            f"## Task\n\n{raw.get('description', '').strip()}\n\n"
            "## Rules\n\nAll computation in FlyDSL kernels; PyTorch only for allocation and views. No other kernel "
            "language or production package, no memoizing outputs, no special-casing inputs.\n\n"
            "## Checks\n\n```\naka-eval compile       # local syntax check and FlyDSL 0.3.2 import (no GPU)\n"
            "aka-eval correctness   # MI355X, against the PyTorch reference, under the source audit\n"
            "aka-eval performance   # MI355X, timing against the FlyDSL baseline\n"
            "aka-eval status        # checks used\n```\n\n"
            f"{FLYDSL_KB_POINTER}"
            f"## Interface\n\n{_without_commands(candidate_doc)}")


AKA_T2F_ROOT = Path(os.environ.get("CC_AKA_T2F_ROOT",
                                   "/shared_inference/yuankach/glm53/datasets/flydsl/aka-torch2flydsl-47c2658"))
V2_REFERENCE_FILES = ("model.py", "test_kernel_harness.py", "cases.json")


def v2_task_dir(task_id: str) -> Path:
    """``torch2flydsl/<name>_kernel`` under the pinned torch2flydsl export's tasks/."""
    path = AKA_T2F_ROOT / "tasks" / task_id
    check_path_allowed(path)
    if not (path / "config.yaml").is_file():
        raise IsolationError(f"{task_id}: no config.yaml under {AKA_T2F_ROOT / 'tasks'}")
    return path


def render_flydsl_v2_workspace(task_id: str, workspace: Path, *, task_version: str) -> dict:
    """Render a schema-v2 torch2flydsl task in the v3 workspace shape: the editable ``kernel.py`` (a stub, or the
    implemented kernel) goes to solution/, the PyTorch model, harness and cases to reference/, and a bundled
    ``flydsl_compat/`` package stays at the workspace root, where the kernel imports it as on the grader (which
    overlays solution/ onto the task root). Returns the entry symbols and initial state."""
    import yaml  # noqa: PLC0415

    if workspace.exists():
        raise IsolationError(f"{workspace} already exists")
    task_root = v2_task_dir(task_id)
    config_text = (task_root / "config.yaml").read_text()
    config = yaml.safe_load(config_text)
    candidate = config["candidate"]
    if candidate.get("editable") != ["kernel.py"]:
        raise IsolationError(f"{task_id}: editable {candidate.get('editable')}, expected [kernel.py]")
    symbols = [entry["symbol"] for entry in candidate.get("entrypoints") or []]
    implemented = candidate.get("initial_state") == "implemented"
    files = {
        "config.yaml": config_text + f"cc:\n  task_id: {task_id}\n  task_version: {task_version}\n"
                       f"  editable: [solution/]\n  target_arch: gfx950\n"
                       f"  initial_state: {candidate.get('initial_state')}\n  entry_symbols: {json.dumps(symbols)}\n",
        "README.md": _flydsl_v2_readme(task_id, (task_root / "README.md").read_text(), symbols, implemented),
        "solution/kernel.py": (task_root / "kernel.py").read_text(),
        **{f"reference/{name}": (task_root / name).read_text() for name in V2_REFERENCE_FILES},
        **{p.relative_to(task_root).as_posix(): p.read_text(encoding="utf-8")
           for p in sorted((task_root / "flydsl_compat").rglob("*"))
           if p.is_file() and "__pycache__" not in p.parts},
        "_aka_eval/__init__.py": "",
        "_aka_eval/evaluate.py": SHIM.replace("compile builds solution/kernel.hip here for gfx950",
                                              "compile imports solution/ here"),
        "_aka_eval/entry.json": json.dumps({"symbols": symbols}) + "\n",
    }
    workspace.mkdir(parents=True)
    for relative, text in files.items():
        path = workspace / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return {"files": sorted(files), "entry_symbols": symbols, "implemented": implemented}


FLYDSL_STUB_START = ("`solution/kernel.py` is an unimplemented stub. Implement it in FlyDSL 0.3.2 and make it faster "
                     "than the PyTorch baseline")
SEED_MODES = ("optimize", "repair")
SEED_STARTS = {
    "optimize": ("`solution/kernel.py` holds a correct FlyDSL 0.3.2 implementation written earlier for this task. "
                 "Make it faster than it is now and than the PyTorch baseline"),
    "repair": ("`solution/kernel.py` holds a FlyDSL 0.3.2 implementation written earlier for this task that does not "
               "pass the grader's checks. Make it pass and make it faster than the PyTorch baseline"),
}


def render_flydsl_seed_workspace(base: Path, workspace: Path, seed_code: str, mode: str, seed_id: str) -> list[str]:
    """A seeded copy of a rendered from-scratch torch2flydsl workspace: ``seed_code`` (a solution bundle or a bare
    kernel.py) replaces solution/, config.yaml's cc block says ``initial_state: implemented`` and ``seed_mode`` and the
    README's opening sentence names the mode. ``base`` is left unchanged."""
    if mode not in SEED_MODES:
        raise ValueError(f"seed mode {mode!r}")
    if workspace.exists():
        raise IsolationError(f"{workspace} already exists")
    config = (base / "config.yaml").read_text()
    readme = (base / "README.md").read_text()
    cc_state = "\n  initial_state: unimplemented\n"
    if cc_state not in config.split("\ncc:\n", 1)[-1] or FLYDSL_STUB_START not in readme:
        raise IsolationError(f"{base} is not a from-scratch FlyDSL workspace")
    head, cc = config.split("\ncc:\n", 1)
    cc = ("\n" + cc).replace(cc_state, f"\n  initial_state: implemented\n  seed_mode: {mode}\n  seed_id: {seed_id}\n", 1)
    if seed_code.startswith(BUNDLE_HEADER):
        files = json.loads(seed_code[len(BUNDLE_HEADER):])["files"]
    else:
        files = {"kernel.py": seed_code}
    if "kernel.py" not in files or any("/" in name or name.startswith(".") for name in files):
        raise IsolationError(f"seed {seed_id}: solution must be flat and hold kernel.py ({sorted(files)})")
    tmp = workspace.with_name(workspace.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.copytree(base, tmp, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.rmtree(tmp / "solution")
    (tmp / "solution").mkdir()
    for name, text in files.items():
        (tmp / "solution" / name).write_text(text, encoding="utf-8")
    (tmp / "config.yaml").write_text(head + "\ncc:" + cc)
    (tmp / "README.md").write_text(readme.replace(FLYDSL_STUB_START, SEED_STARTS[mode], 1))
    tmp.rename(workspace)
    return sorted(files)


def _flydsl_v2_readme(task_id: str, task_readme: str, symbols: list[str], implemented: bool) -> str:
    start = ("`solution/kernel.py` holds a correct FlyDSL 0.3.2 implementation (the baseline). Make it faster"
             if implemented else FLYDSL_STUB_START)
    entries = ", ".join(f"`{s}`" for s in symbols)
    body = re.sub(r"Use the public task-local runner.*?```\n", "", task_readme, flags=re.S)
    body = body.replace("Edit only `candidate.editable` paths from `config.yaml`.", "Edit only `solution/`.")
    return (f"# {task_id}\n\n"
            f"{start} on MI355X (gfx950) while matching the reference within the bound. `solution/kernel.py` is the "
            f"entry module; it must keep the public entry points {entries}. The grader puts every file under "
            "`solution/` at the task root and imports `kernel.py` as a top-level module, so keep `solution/` one "
            "flat directory and use absolute imports between your files (`flydsl_compat` at the workspace root, "
            "if present, is importable the same way).\n\n"
            "`reference/` holds the PyTorch `model.py`, the protected `test_kernel_harness.py` and `cases.json` "
            "(read-only; candidate code may not import them).\n\n"
            "## Checks\n\n```\naka-eval compile       # local syntax check and FlyDSL 0.3.2 import (no GPU)\n"
            "aka-eval correctness   # MI355X, against the PyTorch reference, under the source audit\n"
            f"aka-eval performance   # MI355X, timing against the {'FlyDSL baseline' if implemented else 'PyTorch baseline'}\n"
            "aka-eval status        # checks used\n```\n\n"
            f"{FLYDSL_KB_POINTER}"
            f"## Task contract\n\n{body.split(chr(10), 1)[1].strip()}\n")


def _without_commands(candidate_doc: str) -> str:
    """AKA's CANDIDATE.md without its ``## Commands`` block: in this container the checks are the aka-eval ones
    above, and the sanitizer self-check it lists has no backend here."""
    return re.sub(r"## Commands\n+```sh\n.*?```\n+", "", candidate_doc, flags=re.S)


def _readme(task_id: str, task_yaml: str, candidate_doc: str) -> str:
    import yaml  # noqa: PLC0415

    raw = yaml.safe_load(task_yaml)
    return (f"# {task_id}\n\n"
            "Implement `reference` in `reference/reference.py` as a HIP kernel in `solution/kernel.hip`, registered as "
            "`run`, matching it within the bound and faster than the PyTorch baseline on MI355X (gfx950). "
            "Only `solution/kernel.hip` counts.\n\n"
            f"## Task\n\n{raw.get('description', '').strip()}\n\n"
            "## Rules\n\nNo PyTorch, rocBLAS or hipBLAS calls in the kernel, no memoizing outputs, no special-casing "
            "inputs.\n\n"
            "## Checks\n\n```\naka-eval compile       # local gfx950 build, audit and register/LDS report\n"
            "aka-eval correctness   # MI355X, against the PyTorch reference\n"
            "aka-eval performance   # MI355X, timing against the PyTorch baseline\n"
            "aka-eval counters      # MI355X hardware counters, after correctness passes\n"
            "aka-eval status        # remaining check budgets\n```\n\n"
            f"{KB_POINTER}"
            f"## Interface\n\n{candidate_doc}")


def workspace_tar(workspace: Path, *, with_kb: bool = True) -> bytes:
    """The workspace as a tar stream for ``docker exec -i <c> tar -x -C /workspace``.

    ``with_kb=False`` (the /kb-off ablation arm) drops the README's /kb pointer.
    """
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for path in sorted(workspace.rglob("*")):
            check_path_allowed(path.relative_to(workspace))
            info = tar.gettarinfo(str(path), arcname=path.relative_to(workspace).as_posix())
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            if not with_kb and info.name == "README.md":
                data = path.read_bytes().replace(KB_POINTER.encode(), b"").replace(FLYDSL_KB_POINTER.encode(), b"")
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
            elif path.is_file():
                with path.open("rb") as handle:
                    tar.addfile(info, handle)
            else:
                tar.addfile(info)
    return buffer.getvalue()


def container_args(name: str, image: str, uid: int, gid: int, network: str = "none", *,
                   fwd_dir: str | None = None, sock_root: str | None = None,
                   labels: dict[str, str] | None = None) -> list[str]:
    """``docker run`` arguments for a rollout container (plan §4.2), checked by ``check_docker_args``."""
    args = ["docker", "run", "-d", "--name", name, "--user", f"{uid}:{gid}", "--network", network,
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--pids-limit", "512",
            "--cpus", "2", "--memory", "6g", "--read-only",
            "--tmpfs", f"/workspace:rw,exec,size=512m,uid={uid},gid={gid}",
            "--tmpfs", f"/tmp:rw,exec,size=2g,uid={uid},gid={gid}",
            "--tmpfs", f"/home/agent:rw,size=256m,uid={uid},gid={gid}",
            "-e", "HOME=/home/agent", "-w", "/workspace"]
    for key, value in (labels or {}).items():
        args += ["--label", f"{key}={value}"]
    if fwd_dir:
        args += ["-v", f"{fwd_dir}:/fwd:ro"]
    args += [image, "sleep", "infinity"]
    check_docker_args(args, sock_root)
    return args
