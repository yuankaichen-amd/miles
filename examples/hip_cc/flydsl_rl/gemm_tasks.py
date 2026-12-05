"""GEMM training tasks across dtypes, at blind LLM layer shapes, as torch2flydsl v2 packages (Yuankai, 2026-12-04).

    python3 gemm_tasks.py --out <dir>          # writes <dir>/tasks/torch2flydsl/g_*, index.jsonl, gemm_report.json

Shapes follow one rule fixed before any eval shape was looked at: the (N, K) projections of a Llama-3 8B/70B
layer (q/o 4096x4096, gate/up 14336x4096, down 4096x14336, 70B o 8192x8192, 70B up 28672x8192), at decode-batch
M (16, 128) for the small-M task and prefill M (1024-4096) for the large-M task, plus odd-M correctness cases.
Each reference dequantizes in float32 and multiplies in float32 (bf16/fp16 tasks use torch.matmul directly), so the
PyTorch baseline of a quantized task is dequant + fp32 GEMM. The report gives each case's roofline bound at the
dtype's MI355X peak and the nearest aka13 / AKA v3 GEMM case by operand types and log2 shape distance.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import yaml

import build_flydsl_tasks as B

DATA = Path("/shared_inference/yuankach/glm53/datasets/flydsl")
V3_GEMM = DATA / "aka-flydsl-v3-755f8e17/tasks/flydsl/gemm"
AKA13_GEMM = {"gemm_a16wfp4": ("bf16", "fp4"), "gemm_a4w4": ("fp4", "fp4"), "gemm_a8wfp4": ("fp8", "fp4"),
              "gemm_afp4wfp4": ("fp4", "fp4")}
HBM = 8.0e12
PEAK = {"bf16": 2516.6e12, "fp8": 5033.2e12, "int8": 5033.2e12, "fp4": 10066.3e12}

SMALL = [(16, 4096, 4096), (16, 14336, 4096), (16, 4096, 14336), (128, 8192, 8192)]
LARGE = [(4096, 4096, 4096), (2048, 14336, 4096), (2048, 4096, 14336), (1024, 28672, 8192)]
CHECK_SMALL = [(1, 4096, 4096), (77, 1536, 1024)]
CHECK_LARGE = [(77, 1536, 1024), (256, 256, 512)]

FP4 = '''
_FP4 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def _fp4(q):
    """[R, C // 2] uint8, two e2m1 codes per byte (low nibble first) -> [R, C] float32."""
    lut = torch.tensor(_FP4, device=q.device)
    return torch.stack((lut[(q & 15).long()], lut[(q >> 4).long()]), -1).reshape(q.shape[0], -1)
'''
E8M0 = '''

def _e8m0(s, block=32):
    """[R, C // 32] uint8 biased exponents -> [R, C] float32 scale of every element (2 ** (s - 127))."""
    return torch.exp2(s.float() - 127.0).repeat_interleave(block, dim=1)
'''
FP6 = '''

def _fp6_value(c):
    s, e, m = c >> 5 & 1, c >> 3 & 3, c & 7
    v = m / 8.0 if e == 0 else (1 + m / 8.0) * 2.0 ** (e - 1)
    return -v if s else v


_FP6 = tuple(_fp6_value(c) for c in range(64))


def _fp6(q):
    """[R, C * 3 // 4] uint8, four e2m3 codes per 3 bytes -> [R, C] float32.

    Each 3-byte group is a little-endian 24-bit word; code i of the group is bits 6*i .. 6*i+5. A code is
    sign (bit 5), exponent (bits 3-4, bias 1) and mantissa (bits 0-2); exponent 0 is subnormal (m / 8).
    """
    lut = torch.tensor(_FP6, device=q.device)
    b = q.reshape(q.shape[0], -1, 3).int()
    word = b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16)
    codes = torch.stack([(word >> (6 * i)) & 63 for i in range(4)], -1)
    return lut[codes.long()].reshape(q.shape[0], -1)
'''
INT4 = '''

def _int4(q):
    """[R, C // 2] uint8, two signed int4 codes per byte (low nibble first, two's complement) -> [R, C] float32."""
    v = torch.stack(((q & 15).int(), (q >> 4).int()), -1).reshape(q.shape[0], -1)
    return (v - 16 * (v >= 8).int()).float()
'''


def _fp8(name):
    return {"e4m3": "torch.float8_e4m3fn", "e5m2": "torch.float8_e5m2"}[name]


def specs() -> list[dict]:
    out = []
    for dt, tname in (("bf16", "torch.bfloat16"), ("fp16", "torch.float16")):
        out.append(dict(key=dt, ops=(dt, dt), peak="bf16", act=2, wt=2, outb=2, args="a, w", helpers="",
                        doc=f"C = a @ w^T with a [M, K] and w [N, K] in {dt}, fp32 accumulation, {dt} output.",
                        body="return torch.matmul(a, w.t())",
                        gen=f"a = torch.randn(M, K, device=DEVICE, dtype={tname})\n"
                            f"    w = (torch.randn(N, K, device=DEVICE) * K ** -0.5).to({tname})\n"
                            "    return [a, w]"))
    out.append(dict(key="bf16_f32out", ops=("bf16", "bf16"), peak="bf16", act=2, wt=2, outb=4, args="a, w",
                    helpers="", doc="C = a @ w^T with a [M, K] and w [N, K] in bf16, fp32 accumulation and a float32 "
                                    "output.",
                    body="return torch.matmul(a.float(), w.float().t())",
                    gen="a = torch.randn(M, K, device=DEVICE, dtype=torch.bfloat16)\n"
                        "    w = (torch.randn(N, K, device=DEVICE) * K ** -0.5).to(torch.bfloat16)\n"
                        "    return [a, w]"))
    for f8 in ("e4m3", "e5m2"):
        t = _fp8(f8)
        q = (f"a = (torch.randn(M, K, device=DEVICE) * 2).to({t})\n"
             f"    w = (torch.randn(N, K, device=DEVICE) * 2).to({t})\n"
             "    unit = (1.0 / (4.0 * K ** 0.5)) ** 0.5\n")
        out.append(dict(key=f"fp8_{f8}_pertensor", ops=("fp8", "fp8"), peak="fp8", act=1, wt=1, outb=2,
                        args="a, w, a_scale, w_scale", helpers="",
                        doc=f"Per-tensor scaled fp8 ({f8}) GEMM: out = (a @ w^T) * a_scale * w_scale with a [M, K] and "
                            "w [N, K] in fp8, float32 scales of shape [1], fp32 accumulation, bf16 output.",
                        body="return ((a.float() @ w.float().t()) * (a_scale * w_scale)).to(torch.bfloat16)",
                        gen=q + "    a_scale = unit * (0.8 + 0.4 * torch.rand(1, device=DEVICE))\n"
                                "    w_scale = unit * (0.8 + 0.4 * torch.rand(1, device=DEVICE))\n"
                                "    return [a, w, a_scale, w_scale]"))
        out.append(dict(key=f"fp8_{f8}_perchannel", ops=("fp8", "fp8"), peak="fp8", act=1, wt=1, outb=2,
                        args="a, w, a_scale, w_scale", helpers="",
                        doc=f"Per-token / per-channel scaled fp8 ({f8}) GEMM: out = (a @ w^T) * a_scale * w_scale with "
                            "a [M, K] and w [N, K] in fp8, float32 a_scale [M, 1] and w_scale [1, N], fp32 "
                            "accumulation, bf16 output.",
                        body="return ((a.float() @ w.float().t()) * a_scale * w_scale).to(torch.bfloat16)",
                        gen=q + "    a_scale = unit * (0.5 + torch.rand(M, 1, device=DEVICE))\n"
                                "    w_scale = unit * (0.5 + torch.rand(1, N, device=DEVICE))\n"
                                "    return [a, w, a_scale, w_scale]"))
        out.append(dict(key=f"fp8_{f8}_blockscale", ops=("fp8", "fp8"), peak="fp8", act=1, wt=1, outb=2,
                        args="a, w, a_scale, w_scale", helpers="",
                        doc=f"Block-scaled fp8 ({f8}) GEMM: a [M, K] has one float32 scale per 1x128 block "
                            "(a_scale [M, K // 128]) and w [N, K] one per 128x128 block (w_scale [N // 128, K // 128]); "
                            "out = dequant(a) @ dequant(w)^T, fp32 accumulation, bf16 output.",
                        body="a_f = a.float() * a_scale.repeat_interleave(128, dim=1)\n"
                             "    w_f = w.float() * w_scale.repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)\n"
                             "    return (a_f @ w_f.t()).to(torch.bfloat16)",
                        gen=q + "    a_scale = unit * (0.5 + torch.rand(M, K // 128, device=DEVICE))\n"
                                "    w_scale = unit * (0.5 + torch.rand(N // 128, K // 128, device=DEVICE))\n"
                                "    return [a, w, a_scale, w_scale]"))
    out.append(dict(key="int8_perchannel", ops=("int8", "int8"), peak="int8", act=1, wt=1, outb=2,
                    args="a, w, a_scale, w_scale", helpers="",
                    doc="Per-token / per-channel scaled int8 GEMM: out = (a @ w^T) * a_scale * w_scale with a [M, K] "
                        "and w [N, K] in int8, float32 a_scale [M, 1] and w_scale [1, N], exact integer accumulation, "
                        "bf16 output.",
                    body="return ((a.float() @ w.float().t()) * a_scale * w_scale).to(torch.bfloat16)",
                    gen="a = torch.randint(-127, 128, (M, K), device=DEVICE, dtype=torch.int8)\n"
                        "    w = torch.randint(-127, 128, (N, K), device=DEVICE, dtype=torch.int8)\n"
                        "    unit = (1.0 / (5400.0 * K ** 0.5)) ** 0.5\n"
                        "    a_scale = unit * (0.5 + torch.rand(M, 1, device=DEVICE))\n"
                        "    w_scale = unit * (0.5 + torch.rand(1, N, device=DEVICE))\n"
                        "    return [a, w, a_scale, w_scale]"))
    mx_scale = ("    a_scale = torch.randint(120, 125, (M, K // 32), device=DEVICE, dtype=torch.uint8)\n"
                "    w_scale = torch.randint(120, 125, (N, K // 32), device=DEVICE, dtype=torch.uint8)\n")
    out.append(dict(key="mxfp4", ops=("fp4", "fp4"), peak="fp4", act=0.5 + 1 / 32, wt=0.5 + 1 / 32, outb=2,
                    args="a, a_scale, w, w_scale", helpers=FP4 + E8M0,
                    doc="MXFP4 GEMM (OCP MX): a [M, K] and w [N, K] in fp4 e2m1, two codes per byte along K (low "
                        "nibble first), with one e8m0 scale per 32 K-elements (a_scale [M, K // 32], w_scale "
                        "[N, K // 32], uint8). out = dequant(a) @ dequant(w)^T, fp32 accumulation, bf16 output.",
                    body="return ((_fp4(a) * _e8m0(a_scale)) @ (_fp4(w) * _e8m0(w_scale)).t()).to(torch.bfloat16)",
                    gen="a = torch.randint(0, 256, (M, K // 2), device=DEVICE, dtype=torch.uint8)\n"
                        "    w = torch.randint(0, 256, (N, K // 2), device=DEVICE, dtype=torch.uint8)\n"
                        + mx_scale + "    return [a, a_scale, w, w_scale]"))
    out.append(dict(key="mxfp6", ops=("fp6", "fp6"), peak="fp4", act=0.75 + 1 / 32, wt=0.75 + 1 / 32, outb=2,
                    args="a, a_scale, w, w_scale", helpers=FP6 + E8M0,
                    doc="MXFP6 GEMM (OCP MX): a [M, K] and w [N, K] in fp6 e2m3, four codes per 3 bytes along K, "
                        "with one e8m0 scale per 32 K-elements (a_scale [M, K // 32], w_scale [N, K // 32], uint8). "
                        "out = dequant(a) @ dequant(w)^T, fp32 accumulation, bf16 output.",
                    body="return ((_fp6(a) * _e8m0(a_scale)) @ (_fp6(w) * _e8m0(w_scale)).t()).to(torch.bfloat16)",
                    gen="a = torch.randint(0, 256, (M, K * 3 // 4), device=DEVICE, dtype=torch.uint8)\n"
                        "    w = torch.randint(0, 256, (N, K * 3 // 4), device=DEVICE, dtype=torch.uint8)\n"
                        + mx_scale + "    return [a, a_scale, w, w_scale]"))
    out.append(dict(key="a16w4_int4_group128", ops=("bf16", "int4"), peak="bf16", act=2, wt=0.5 + 2 / 128, outb=2,
                    args="a, w, w_scale", helpers=INT4,
                    doc="Weight-only int4 GEMM: bf16 activations a [M, K]; w [N, K] in signed int4, two codes per "
                        "byte along K (low nibble first), with one bf16 scale per 128 K-elements (w_scale "
                        "[N, K // 128]). out = a @ dequant(w)^T, fp32 accumulation, bf16 output.",
                    body="w_f = _int4(w) * w_scale.float().repeat_interleave(128, dim=1)\n"
                         "    return (a.float() @ w_f.t()).to(torch.bfloat16)",
                    gen="a = torch.randn(M, K, device=DEVICE, dtype=torch.bfloat16)\n"
                        "    w = torch.randint(0, 256, (N, K // 2), device=DEVICE, dtype=torch.uint8)\n"
                        "    w_scale = ((0.5 + torch.rand(N, K // 128, device=DEVICE)) / (4.6 * K ** 0.5))"
                        ".to(torch.bfloat16)\n"
                        "    return [a, w, w_scale]"))
    out.append(dict(key="a16w8_fp8_perchannel", ops=("bf16", "fp8"), peak="bf16", act=2, wt=1, outb=2,
                    args="a, w, w_scale", helpers="",
                    doc="Weight-only fp8 GEMM: bf16 activations a [M, K]; w [N, K] in fp8 e4m3 with a float32 scale "
                        "per output channel (w_scale [N, 1]). out = a @ (w * w_scale)^T, fp32 accumulation, bf16 "
                        "output.",
                    body="return (a.float() @ (w.float() * w_scale).t()).to(torch.bfloat16)",
                    gen="a = torch.randn(M, K, device=DEVICE, dtype=torch.bfloat16)\n"
                        "    w = (torch.randn(N, K, device=DEVICE) * 2).to(torch.float8_e4m3fn)\n"
                        "    w_scale = (0.5 + torch.rand(N, 1, device=DEVICE)) / (2.0 * K ** 0.5)\n"
                        "    return [a, w, w_scale]"))
    out.append(dict(key="a8w4_fp8_mxfp4", ops=("fp8", "fp4"), peak="fp8", act=1, wt=0.5 + 1 / 32, outb=2,
                    args="a, a_scale, w, w_scale", helpers=FP4 + E8M0,
                    doc="Mixed fp8 x MXFP4 GEMM: activations a [M, K] in fp8 e4m3 with a float32 scale per token "
                        "(a_scale [M, 1]); w [N, K] in MXFP4 (e2m1, two codes per byte along K, low nibble first) with "
                        "one e8m0 scale per 32 K-elements (w_scale [N, K // 32], uint8). out = dequant(a) @ "
                        "dequant(w)^T, fp32 accumulation, bf16 output.",
                    body="return ((a.float() * a_scale) @ (_fp4(w) * _e8m0(w_scale)).t()).to(torch.bfloat16)",
                    gen="a = (torch.randn(M, K, device=DEVICE) * 2).to(torch.float8_e4m3fn)\n"
                        "    a_scale = (0.5 + torch.rand(M, 1, device=DEVICE)) / (0.18 * K ** 0.5)\n"
                        "    w = torch.randint(0, 256, (N, K // 2), device=DEVICE, dtype=torch.uint8)\n"
                        "    w_scale = torch.randint(120, 125, (N, K // 32), device=DEVICE, dtype=torch.uint8)\n"
                        "    return [a, a_scale, w, w_scale]"))
    return out


def model_source(spec: dict, shape: tuple[int, int, int]) -> str:
    m, n, k = shape
    return (f'"""{spec["doc"]}"""\n\nimport torch\nimport torch.nn as nn\n\nM = {m}\nN = {n}\nK = {k}\n'
            f'DEVICE = "cuda" if torch.cuda.is_available() else "cpu"\n{spec["helpers"]}\n\n'
            f'def module_fn({spec["args"]}):\n    """{spec["doc"]}"""\n    {spec["body"]}\n\n\n'
            "class Model(nn.Module):\n    def __init__(self):\n        super().__init__()\n\n"
            f'    def forward(self, {spec["args"]}, fn=module_fn):\n        return fn({spec["args"]})\n\n\n'
            f'def get_inputs():\n    {spec["gen"]}\n\n\ndef get_init_inputs():\n    return []\n')


def roofline(spec: dict, shape: tuple[int, int, int]) -> dict:
    m, n, k = shape
    nbytes = m * k * spec["act"] + n * k * spec["wt"] + m * n * spec["outb"]
    t_mat, t_hbm = 2.0 * m * n * k / PEAK[spec["peak"]], nbytes / HBM
    return {"bound": "MFMA" if t_mat >= t_hbm else "memory", "tsol_us": round(max(t_mat, t_hbm) * 1e6, 2),
            "mat_over_hbm": round(t_mat / t_hbm, 2)}


def readme(name: str, spec: dict) -> str:
    return (f"# {name.split('/')[-1]}: torch2flydsl training task\n\n{spec['doc']}\n\nImplement `module_fn` from "
            "`reference/model.py` as a FlyDSL kernel. The entry point is `flydsl_module_fn` in `solution/kernel.py`, "
            "with the same signature and semantics as `module_fn`. Performance is timed at the listed shapes against "
            "the PyTorch model.\n\nThe cases change the module constants `M`, `N` and `K` of `reference/model.py`; "
            "support every shape in `reference/cases.json` without hardcoding one.\n")


def _dt(name: str, op: str) -> str:
    if "fp4" in op and name in ("uint8", "float4_e2m1fn_x2"):
        return "fp4"
    return {"bfloat16": "bf16", "float16": "fp16", "float8_e4m3fn": "fp8", "float8_e4m3fnuz": "fp8",
            "float8_e5m2": "fp8", "int8": "int8", "float4_e2m1fn_x2": "fp4"}.get(name, name)


def eval_gemm_cases() -> list[dict]:
    cases = []
    for path in sorted(V3_GEMM.glob("*/*/task.yaml")):
        task = yaml.safe_load(path.read_text())
        op = task["operator"]["name"]
        axes = task["interface"]["axes"]
        const = {k: v["value"] for k, v in axes.items() if v.get("kind") == "const"}
        inputs = [v for v in task["interface"]["inputs"].values() if v.get("kind") == "tensor"]
        weight = next((v for v in inputs if v.get("role") == "weight"), inputs[-1])
        ops = (_dt(inputs[0]["dtype"], op), _dt(weight["dtype"], op))
        work = json.loads((path.parent / "workloads.json").read_text())
        for case in work["cases"]:
            if "performance" not in case.get("checks", []):
                continue
            ax = {**const, **case.get("axes", {})}
            m = ax.get("m", 1) * ax.get("b", 1)
            cases.append({"eval": f"v3:{op}/{path.parent.name}", "ops": ops,
                          "shape": (int(m), int(ax.get("n", 0)), int(ax.get("k", 0)))})
    for op, ops in AKA13_GEMM.items():
        manifest = json.loads((DATA / f"aka-torch2flydsl-47c2658/tasks/torch2flydsl/{op}_kernel/cases.json")
                              .read_text())
        for case in manifest["cases"]:
            p = case["params"]
            if "performance" in case.get("checks", []) and {"m", "n", "k"} <= set(p):
                cases.append({"eval": f"aka13:{op}", "ops": ops, "shape": (p["m"], p["n"], p["k"])})
    return cases


def log_distance(a, b) -> float:
    return math.sqrt(sum((math.log2(max(x, 1)) - math.log2(max(y, 1))) ** 2 for x, y in zip(a, b)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    evals = eval_gemm_cases()
    index, report = [], []
    for spec in specs():
        for size, perf, check in (("smallm", SMALL, CHECK_SMALL), ("largem", LARGE, CHECK_LARGE)):
            name = f"torch2flydsl/g_{spec['key']}_{size}"
            cases = ([{"name": f"m{m}_n{n}_k{k}", "seed": 42, "overrides": {"M": m, "N": n, "K": k}, "perf": True}
                      for m, n, k in perf] +
                     [{"name": f"m{m}_n{n}_k{k}", "seed": 7, "overrides": {"M": m, "N": n, "K": k}, "perf": False}
                      for m, n, k in check])
            label = {"task_id": name, "pipeline": "A"}
            B.write_package(out, name, B.package_files(label, model_source(spec, perf[0]), B.stub(
                model_source(spec, perf[0])), readme(name, spec), cases))
            rows = []
            for shape in perf:
                same = [e for e in evals if e["ops"] == spec["ops"]]
                near_same = min(same, key=lambda e: log_distance(shape, e["shape"]), default=None)
                near_any = min(evals, key=lambda e: log_distance(shape, e["shape"]))
                rows.append({"shape": shape, **roofline(spec, shape),
                             "nearest_same_dtype": near_same and {"eval": near_same["eval"],
                                                                  "shape": near_same["shape"],
                                                                  "d": round(log_distance(shape, near_same["shape"]),
                                                                             2)},
                             "nearest_any": {"eval": near_any["eval"], "ops": near_any["ops"],
                                             "shape": near_any["shape"],
                                             "d": round(log_distance(shape, near_any["shape"]), 2)}})
            bound = max(("MFMA", "memory"), key=lambda b: sum(r["bound"] == b for r in rows))
            mfma50 = bound == "MFMA" and max(r["tsol_us"] for r in rows if r["bound"] == "MFMA") >= 50
            index.append({"task_id": name, "source_task_id": None, "pipeline": "A", "difficulty": "G",
                          "family": "gemm", "dtype": spec["key"], "operands": list(spec["ops"]), "bound": bound,
                          "tsol_us": max(r["tsol_us"] for r in rows), "mfma50": mfma50, "implemented": False,
                          "perturbed_case": True})
            report.append({"task_id": name, "dtype": spec["key"], "operands": spec["ops"], "bound": bound,
                           "mfma50": mfma50, "cases": rows})
    (out / "index.jsonl").write_text("".join(json.dumps(r) + "\n" for r in index))
    (out / "gemm_report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"wrote {len(index)} gemm packages; MFMA-bound (SOL >= 50 us) {sum(r['mfma50'] for r in index)}")


if __name__ == "__main__":
    main()
