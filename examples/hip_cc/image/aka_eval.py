#!/usr/bin/env python3
"""aka-eval: the agent's check commands inside a hip-cc-rollout container (plan §7.1, §7.3).

    aka-eval compile       local gfx950 build (no GPU): AKA source audit, compiler errors, the
                           op-schema check and a per-kernel resource report
    aka-eval correctness   MI355X correctness on Crusoe, through the node's eval-proxy
    aka-eval performance   MI355X timing against the PyTorch baseline, through the eval-proxy
    aka-eval counters      MI355X hardware counters (observation only), through the eval-proxy
    aka-eval status        remaining check budgets
    aka-eval submit [PATH] put PATH (a file: the entry file; a flat directory: all of solution/) in solution/ and
                           run a correctness check on it; solution/ at the end of the episode is what is graded
    aka-eval run -- CMD    CMD on an MI355X in a fresh copy of the task package, solution/ as its root files
                           (kernel.py) and any -f files at their workspace paths (when the run enables it);
                           prints the exit code, stdout and stderr

A reply over OUTPUT_CAP characters is printed as its head and tail; the full text goes to /workspace/aka-out/.

Only /workspace/solution/kernel.hip is built or sent; with CC_TARGET_LANGUAGE=flydsl every file under
/workspace/solution/ is sent as one bundle (cc_workspace.solution_bundle builds the same string) and compile
byte-compiles and imports it under the image's FlyDSL. The eval-proxy owns every budget, including
the compile budget, so deleting files in the container doesn't reset anything.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

WORKSPACE = Path(os.environ.get("CC_WORKSPACE", "/workspace"))
LANGUAGE = os.environ.get("CC_TARGET_LANGUAGE", "hip")
SOURCE = WORKSPACE / "solution" / ("kernel.hip" if LANGUAGE == "hip" else "kernel.py")
BUNDLE_HEADER = "#aka-solution-bundle v1\n"
IMPORT_TIMEOUT_S = 120
CONTRACT = WORKSPACE / "_aka_eval" / "contract.json"
EVAL_URL = os.environ.get("CC_EVAL_URL", "http://127.0.0.1:8081")
TOKEN_FILE = Path(os.environ.get("CC_EVAL_TOKEN_FILE", "/home/agent/.cc/eval_token"))
BUILD_ROOT = Path(os.environ.get("CC_BUILD_ROOT", "/tmp/aka-build"))
ARCH = "gfx950"
# hipcc's Clang 18+ mangles at::TensorBase::const_data_ptr<T>() differently from libtorch's (Clang 17) export, so
# kernels calling it build but fail to load with an undefined symbol unless the old ABI is requested.
FLAGS = ("-O3", "-fclang-abi-compat=17")
REMARK_FLAG = "-Rpass-analysis=kernel-resource-usage"
LDS_BYTES = 163840
LDS_GRANULE = 1280
COMPILE_TIMEOUT_S = 300
ERROR_LINES = 20
REMOTE_ACTIONS = ("correctness", "performance", "counters")
USAGE = ("usage: aka-eval compile|correctness|performance|counters|status\n"
         "       aka-eval submit [PATH]\n"
         "       aka-eval run [-f PATH]... [-t SECONDS] -- COMMAND...")
RUN_DEFAULT_TIMEOUT_S = 300
RUN_MAX_TIMEOUT_S = 600
# Under the container's Bash output limit (BASH_MAX_OUTPUT_LENGTH, cc_runner.TOOL_OUTPUT_CHARS) so a check or
# run reply reaches the model whole or as this head and tail, never cut again by Claude Code.
OUTPUT_CAP = 15000
OUTPUT_DIR = WORKSPACE / "aka-out"


def proxy(path: str, payload: dict, timeout: float) -> dict:
    try:
        token = TOKEN_FILE.read_text().strip()
    except OSError:
        return {"ok": False, "text": "eval-proxy is not configured in this container; check not run"}
    request = urllib.request.Request(EVAL_URL.rstrip("/") + path, data=json.dumps(payload).encode(),
                                     headers={"content-type": "application/json", "authorization": "Bearer " + token})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as exc:
        try:
            return json.loads(exc.read())
        except ValueError:
            return {"ok": False, "text": f"eval-proxy error {exc.code}"}
    except (OSError, ValueError) as exc:
        return {"ok": False, "text": f"eval-proxy unreachable ({type(exc).__name__}); check not run, not counted"}


def code_sha(code: str) -> str:
    return hashlib.sha256(code.encode()).hexdigest()


def _round_up(value: int, granule: int) -> int:
    return -(-value // granule) * granule


REMARK = re.compile(r"remark:[ \t]+([A-Za-z][A-Za-z ]*(?:\[[^\]\n]*\])?):[ \t]+([^\n\[]+?)[ \t]*"
                    r"\[-Rpass-analysis=kernel-resource-usage\]")
FIELDS = {"VGPRs": "vgpr", "AGPRs": "agpr", "SGPRs": "sgpr", "TotalSGPRs": "sgpr", "ScratchSize [bytes/lane]": "scratch",
          "VGPRs Spill": "vgpr_spill", "SGPRs Spill": "sgpr_spill", "LDS Size [bytes/block]": "lds",
          "Occupancy [waves/SIMD]": "occupancy", "Dynamic Stack": "dynamic_stack"}


def parse_resource_remarks(text: str) -> list[dict]:
    """Per-kernel fields from clang's ``-Rpass-analysis=kernel-resource-usage`` remarks."""
    kernels: list[dict] = []
    for key, value in REMARK.findall(text):
        key, value = key.strip(), value.strip()
        if key == "Function Name":
            kernels.append({"name": value})
        elif kernels and key in FIELDS:
            field = FIELDS[key]
            kernels[-1][field] = value if field == "dynamic_stack" else int(value) if value.isdigit() else value
    unique, seen = [], set()
    for kernel in kernels:
        key = json.dumps(kernel, sort_keys=True)
        if key not in seen:
            seen.add(key)
            unique.append(kernel)
    return unique


def sanitize_name(name: str, demangled: dict[str, str]) -> str:
    text = demangled.get(name, name)
    text = re.sub(r"[^A-Za-z0-9_:<>,() *&]", "", text)
    return text if len(text) <= 80 else text[:77] + "..."


def demangle(names: list[str]) -> dict[str, str]:
    tool = Path(os.environ.get("ROCM_PATH", "/opt/rocm")) / "lib" / "llvm" / "bin" / "llvm-cxxfilt"
    if not names or not tool.is_file():
        return {}
    try:
        out = subprocess.run([str(tool)], input="\n".join(names), capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    return dict(zip(names, out.splitlines()))


def resource_report(kernels: list[dict]) -> str:
    if not kernels:
        return "resources: no device kernels reported by the compiler"
    names = demangle([k["name"] for k in kernels])
    lines = ["resources (gfx950, per kernel):"]
    for kernel in kernels:
        lds = int(kernel.get("lds", 0) or 0)
        occ_lds = LDS_BYTES // _round_up(lds, LDS_GRANULE) if lds else None
        lines.append(
            f"- {sanitize_name(kernel['name'], names)}: VGPR {kernel.get('vgpr', '?')}, AGPR {kernel.get('agpr', '?')}, "
            f"SGPR {kernel.get('sgpr', '?')}, scratch {kernel.get('scratch', '?')} B/lane, spills "
            f"{kernel.get('vgpr_spill', 0)} VGPR / {kernel.get('sgpr_spill', 0)} SGPR, LDS {lds} B, "
            f"occupancy {kernel.get('occupancy', '?')} waves/SIMD"
            + (f", occ_lds {occ_lds} workgroups/CU" if occ_lds is not None else ""))
    return "\n".join(lines)


def first_errors(log: str) -> str:
    keep = [line for line in log.splitlines()
            if ("error" in line or "fatal" in line or line.startswith((" ", "\t")) and "|" in line)
            and "-Rpass-analysis" not in line and not line.startswith(("[", "FAILED:", "ninja:"))
            and "clang++" not in line and "hipcc" not in line]
    keep = keep or log.strip().splitlines()[-ERROR_LINES:]
    return "\n".join(line[:300] for line in keep[:ERROR_LINES])


BUILD_SCRIPT = r"""
import os, sys, torch
from torch.utils import cpp_extension
os.environ["PYTORCH_ROCM_ARCH"] = sys.argv[3]
cpp_extension.load(name=sys.argv[1], sources=[sys.argv[2]], extra_include_paths=[os.path.dirname(sys.argv[2])],
                   extra_cuda_cflags=sys.argv[4:], build_directory=os.path.dirname(os.path.dirname(sys.argv[2])),
                   is_python_module=False, verbose=True)
op = getattr(getattr(torch.ops, sys.argv[1]), "run").default
print("ARENA_SCHEMA " + str(op._schema))
"""


def check_schema(schema_text: str) -> str | None:
    """AKA loader._check_op_schema against the workspace contract summary."""
    import torch  # noqa: PLC0415

    contract = json.loads(CONTRACT.read_text())
    call_keys = list(contract["inputs"]) + list(contract["outputs"])
    checked = set(contract["outputs"]) | set(contract.get("mutable", ()))
    schema = torch._C.parse_schema(schema_text)
    names = [argument.name for argument in schema.arguments]
    if sorted(names) != sorted(call_keys):
        return f"run takes {names}, not the call keys {call_keys}"
    writes = {a.name for a in schema.arguments if a.alias_info is not None and a.alias_info.is_write}
    if writes != checked or schema.returns:
        return f"{schema} must write exactly {sorted(checked)}, each a Tensor(a!), and return ()"
    return None


def compile_candidate(code: str) -> tuple[bool, str]:
    sys.path.insert(0, "/opt/cc")
    from aka_audit import PolicyError, audit_hip_sources  # noqa: PLC0415

    lines = []
    try:
        audit_hip_sources({"kernel.hip": code}, "kernel.hip")
        lines.append("audit: OK")
        audit_ok = True
    except PolicyError as exc:
        lines.append(f"audit: FAIL: {exc}")
        audit_ok = False
    digest = code_sha(code)[:16]
    package = f"aka_hip_candidate_{digest}"
    build = BUILD_ROOT / package
    (build / "src").mkdir(parents=True, exist_ok=True)
    source = build / "src" / "kernel.hip"
    source.write_text(code)
    env = {**os.environ, "MAX_JOBS": "2", "OMP_NUM_THREADS": "1"}
    try:
        proc = subprocess.run([sys.executable, "-c", BUILD_SCRIPT, package, str(source), ARCH, *FLAGS, REMARK_FLAG],
                              capture_output=True, text=True, timeout=COMPILE_TIMEOUT_S, env=env, cwd=str(build))
        log = proc.stdout + proc.stderr
        built = proc.returncode == 0
    except subprocess.TimeoutExpired as exc:
        log = (exc.stdout or b"").decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        built = False
        lines.append(f"compile: TIMEOUT after {COMPILE_TIMEOUT_S}s")
    schema = next((line[len("ARENA_SCHEMA "):] for line in log.splitlines() if line.startswith("ARENA_SCHEMA ")), None)
    if built and schema:
        problem = check_schema(schema)
        lines.insert(0, "compile: OK (gfx950)" if problem is None else f"compile: FAIL: {problem}")
        built = problem is None
    elif built:
        lines.insert(0, "compile: FAIL: solution/kernel.hip registers no op run in "
                        "TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, m)")
        built = False
    elif not any(line.startswith("compile: TIMEOUT") for line in lines):
        lines.insert(0, "compile: FAIL\n" + first_errors(log))
    kernels = parse_resource_remarks(log)
    saved = build / "resources.json"
    if kernels:
        saved.write_text(json.dumps(kernels))
    elif built and saved.is_file():
        # ninja skips an unchanged build, so the remarks come from the first build of this code
        kernels = json.loads(saved.read_text())
    lines.append(resource_report(kernels))
    return built and audit_ok, "\n".join(lines)


def read_code() -> str:
    if LANGUAGE == "hip":
        return SOURCE.read_text(encoding="utf-8", errors="replace")
    root = WORKSPACE / "solution"
    files = {p.relative_to(root).as_posix(): p.read_text(encoding="utf-8", errors="replace")
             for p in sorted(root.rglob("*")) if p.is_file() and "__pycache__" not in p.parts}
    return BUNDLE_HEADER + json.dumps({"entry": "kernel.py", "files": files}, sort_keys=True, indent=0)


# AKA's loader imports solution/ as one flat package, so relative imports (the vendored buffer_ops fallback) work.
IMPORT_SCRIPT = r'''
import importlib, sys, types
import flydsl
print("FLYDSL_VERSION", getattr(flydsl, "__version__", "?"))
symbols = sys.argv[2].split(",")
if len(sys.argv) > 3:
    # schema-v2 tasks: the grader imports kernel.py as a top-level module next to the task's own packages
    sys.path[:0] = [sys.argv[1], sys.argv[3]]
    module = importlib.import_module("kernel")
else:
    package = types.ModuleType("aka_candidate")
    package.__path__ = [sys.argv[1]]
    package.__package__ = "aka_candidate"
    sys.modules["aka_candidate"] = package
    module = importlib.import_module("aka_candidate.kernel")
missing = [s for s in symbols if not callable(getattr(module, s, None))]
if missing:
    sys.exit("solution/kernel.py defines no callable " + ", ".join(missing))
'''

# A schema-v2 (torch2flydsl) workspace names its entry points here; v3 workspaces have one entry, run.
ENTRY_FILE = WORKSPACE / "_aka_eval" / "entry.json"


def import_args(build: Path) -> list[str]:
    if ENTRY_FILE.is_file():
        return [str(build), ",".join(json.loads(ENTRY_FILE.read_text())["symbols"]), str(WORKSPACE)]
    return [str(build), "run"]


def compile_flydsl(code: str) -> tuple[bool, str]:
    """Syntax, then an import of solution/kernel.py under the image's FlyDSL (no GPU: kernels are traced and
    launched only on MI355X). The AKA source audit runs with the remote checks."""
    if not SOURCE.is_file():
        return False, "compile: FAIL: solution/kernel.py is missing"
    files = json.loads(code[len(BUNDLE_HEADER):])["files"]
    nested = [p for p in files if p.endswith(".py") and ("/" in p or p == "__init__.py")]
    if nested:
        return False, (f"compile: FAIL: solution/ Python sources are one flat package; {nested[0]} is not allowed "
                       "(the grader rejects it too)")
    build = BUILD_ROOT / f"flydsl_{code_sha(code)[:16]}"
    for relative, text in files.items():
        path = build / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    for relative, text in files.items():
        if relative.endswith(".py"):
            try:
                compile(text, f"solution/{relative}", "exec")
            except SyntaxError as exc:
                return False, f"compile: FAIL: solution/{relative}:{exc.lineno}: {exc.msg}"
    env = {**os.environ, "OMP_NUM_THREADS": "1", "HIP_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}
    try:
        proc = subprocess.run([sys.executable, "-c", IMPORT_SCRIPT, *import_args(build)], capture_output=True, text=True,
                              timeout=IMPORT_TIMEOUT_S, env=env, cwd=str(build))
    except subprocess.TimeoutExpired:
        return False, f"compile: TIMEOUT: importing solution/kernel.py took over {IMPORT_TIMEOUT_S}s"
    version = next((line.split()[1] for line in proc.stdout.splitlines() if line.startswith("FLYDSL_VERSION")), "?")
    if proc.returncode != 0:
        tail = "\n".join((proc.stderr or proc.stdout).strip().splitlines()[-ERROR_LINES:])
        return False, f"compile: FAIL (FlyDSL {version} import of solution/kernel.py)\n{tail}"
    return True, f"compile: OK (FlyDSL {version} import; {len(files)} file(s) under solution/)"


def _tree(path: Path) -> list[Path]:
    items = [path] if path.is_file() else sorted(path.rglob("*")) if path.is_dir() else []
    return [p for p in items if p.is_file() and "__pycache__" not in p.parts]


def run_files(extra: list[str]) -> tuple[dict[str, str], str | None]:
    """The run's files keyed by their path in the task package: solution/ lands in the package root (so
    solution/kernel.py is the package's kernel.py, as when graded), each named file or directory at its
    /workspace-relative path."""
    root = WORKSPACE.resolve()
    solution = (WORKSPACE / "solution").resolve()
    files = {p.resolve().relative_to(solution).as_posix(): p for p in _tree(solution)}
    for name in extra:
        path = (Path(name) if Path(name).is_absolute() else Path.cwd() / name).resolve()
        if path != root and root not in path.parents:
            return {}, f"{name} is outside /workspace"
        if not path.exists():
            return {}, f"{name} does not exist"
        if path == solution or solution in path.parents:
            continue
        files.update({p.resolve().relative_to(root).as_posix(): p for p in _tree(path)})
    return {key: p.read_text(encoding="utf-8", errors="replace") for key, p in files.items()}, None


def cap_output(action: str, text: str, cap: int = OUTPUT_CAP) -> str:
    """At most ``cap`` characters, head and tail; the full text is saved under /workspace/aka-out/ and named."""
    if len(text) <= cap:
        return text
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    index = 1 + sum(1 for _ in OUTPUT_DIR.glob(f"{action}-*.txt"))
    saved = OUTPUT_DIR / f"{action}-{index}.txt"
    saved.write_text(text)
    note = f"\n[... {{}} chars omitted; full output ({len(text)} chars) saved to {saved} ...]\n"
    keep = cap - len(note.format(len(text)))
    head = keep // 2
    omitted = len(text) - keep
    return text[:head] + note.format(omitted) + text[len(text) - (keep - head):]


def run_command(argv: list[str]) -> int:
    extra, timeout, rest = [], RUN_DEFAULT_TIMEOUT_S, list(argv)
    while rest and rest[0] != "--":
        flag = rest.pop(0)
        if flag in ("-f", "--file") and rest:
            extra.append(rest.pop(0))
        elif flag in ("-t", "--timeout") and rest and rest[0].isdigit():
            timeout = max(1, min(RUN_MAX_TIMEOUT_S, int(rest.pop(0))))
        else:
            rest.insert(0, flag)
            break
    if rest and rest[0] == "--":
        rest.pop(0)
    if not rest:
        print(USAGE, file=sys.stderr)
        return 2
    cmd = rest[0] if len(rest) == 1 else " ".join(shlex.quote(part) for part in rest)
    files, problem = run_files(extra)
    if problem:
        print(f"run not sent: {problem}")
        return 2
    # The eval-proxy waits for a free MI355X behind grading and checks; it answers before this.
    reply = proxy("/run", {"files": files, "cmd": cmd, "timeout_s": timeout}, 4 * 3600)
    print(cap_output("run", reply.get("text", json.dumps(reply)[:2500])))
    return 0 if reply.get("ok") and reply.get("text", "").startswith("run on MI355X: exit 0") else 1


def place_submission(name: str) -> str | None:
    """Copy a file (it becomes the entry file) or a flat directory (its files replace solution/) into solution/."""
    import shutil  # noqa: PLC0415

    root, solution = WORKSPACE.resolve(), (WORKSPACE / "solution").resolve()
    path = (Path(name) if Path(name).is_absolute() else Path.cwd() / name).resolve()
    if path != root and root not in path.parents:
        return f"{name} is outside /workspace"
    if not path.exists():
        return f"{name} does not exist"
    if path == solution or path == SOURCE.resolve():
        return None
    if path.is_file():
        shutil.copyfile(path, SOURCE)
        return None
    files = [p for p in path.iterdir() if p.is_file()]
    if not any(p.name == SOURCE.name for p in files):
        return f"{name} has no {SOURCE.name}"
    for old in solution.iterdir():
        if old.is_file():
            old.unlink()
    for p in files:
        shutil.copyfile(p, solution / p.name)
    return None


def submit_command(argv: list[str]) -> int:
    if len(argv) > 1:
        print("usage: aka-eval submit [PATH]", file=sys.stderr)
        return 2
    if argv:
        problem = place_submission(argv[0])
        if problem:
            print(f"submit: not done: {problem}")
            return 2
    code = read_code()
    reply = proxy("/submit", {"code": code, "source": argv[0] if argv else "solution/"}, 1800)
    print(cap_output("submit", reply.get("text", json.dumps(reply)[:2500])))
    return 0 if reply.get("ok") else 1


def main(argv: list[str]) -> int:
    if argv and argv[0] == "run":
        return run_command(argv[1:])
    if argv and argv[0] == "submit":
        return submit_command(argv[1:])
    if len(argv) != 1 or argv[0] not in ("compile", "status", *REMOTE_ACTIONS):
        print(USAGE, file=sys.stderr)
        return 2
    action = argv[0]
    if action == "status":
        print(proxy("/status", {}, 30).get("text", ""))
        return 0
    code = read_code()
    if action == "compile":
        grant = proxy("/compile", {"sha256": code_sha(code)}, 30)
        if not grant.get("ok"):
            print(grant.get("text", "compile not allowed"))
            return 3
        ok, report = compile_candidate(code) if LANGUAGE == "hip" else compile_flydsl(code)
        proxy("/compile/result", {"sha256": code_sha(code), "ok": ok}, 30)
        print(report)
        print(grant.get("text", ""))
        return 0 if ok else 1
    reply = proxy("/check", {"action": action, "code": code}, 1800)
    print(cap_output(action, reply.get("text", json.dumps(reply)[:2500])))
    return 0 if reply.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
