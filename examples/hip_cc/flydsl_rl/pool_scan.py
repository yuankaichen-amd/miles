"""Scan every train_v3 row on the meta device: roofline counts, bound class, decontamination, fp64 and perturbation.

    python3 pool_scan.py --train train_v3.jsonl --out scan.jsonl --procs 30     # Slurm CPU node, not the login node

Per row it runs ``Model(*get_init_inputs())(*get_inputs())`` at the reference's default shapes, on meta tensors,
under the aka38 counter (``aka38-training-task-bounds/count.py``: FLOPs of matmul/conv/attention, one vector op per
element, SFU ops, bytes = inputs + parameters + outputs once). It repeats the run with the shape constants perturbed
the way the old sandbox grader did, so the package builder knows whether the perturbed correctness case is usable.
It also records the 8-token shingle containment of every aka13 ``model.py`` and v3 ``reference.py`` in the row.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import re
import signal
import sys
import types
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
COUNT_DIR = Path("/shared_inference/yuankach/glm53/hip-cc/rl-main/aka38-training-task-bounds")
DATA = Path("/shared_inference/yuankach/glm53/datasets/flydsl")
V3_ROOT = DATA / "aka-flydsl-v3-755f8e17" / "tasks" / "flydsl"
AKA13_ROOT = DATA / "aka-torch2flydsl-47c2658" / "tasks" / "torch2flydsl"
AKA13 = ("dynamic_mxfp8_quant", "fmoe_fp8_blockscale_g1u1", "fmoe_g1u1_tkw1", "gemm_a16wfp4", "gemm_a4w4",
         "gemm_a8wfp4", "gemm_afp4wfp4", "moe_2stage_generic", "rope_fwd", "rope_thd_fwd", "silu_and_mul_quant",
         "jagged_dense_bmm", "moe_sorting")

HBM, MAT32, MAT16, VEC, SFU = 8.0e12, 157.3e12, 2516.6e12, 157.3e12, 256 * 16 * 2.4e9
GROUP = {"hbm": "memory", "mat": "MFMA", "vec": "vector ALU", "sfu": "vector ALU"}
FP64 = re.compile(r"float64|\.double\(\)|torch\.double\b")
SHAPE_CONSTS = ("batch_size", "height", "width", "depth", "seq_len", "seq_length")
PERTURB = {"batch_size": 7, "height": 130, "width": 251, "depth": 11, "seq_len": 123, "seq_length": 123}
TIMEOUT_S = 90


def perturbed_source(src: str) -> tuple[str, list[str]]:
    changed = []
    for name in SHAPE_CONSTS:
        new = re.sub(rf"^{name}\s*=\s*\d+", f"{name} = {PERTURB[name]}", src, flags=re.M)
        if new != src:
            src, changed = new, changed + [name]
    return src, changed


def tokens(text: str) -> list[str]:
    return re.findall(r"[A-Za-z_]\w*|\d+|[^\s\w]", text)


def shingles(text: str, n: int = 8) -> set[int]:
    t = tokens(text)
    return {int.from_bytes(hashlib.blake2b(" ".join(t[i:i + n]).encode(), digest_size=8).digest(), "little")
            for i in range(max(0, len(t) - n + 1))}


def eval_refs() -> dict[str, set[int]]:
    refs = {}
    for path in sorted(V3_ROOT.glob("*/*/*/reference.py")):
        refs["v3:" + "/".join(path.parts[-4:-1])] = shingles(path.read_text(errors="replace"))
    for name in AKA13:
        path = AKA13_ROOT / f"{name}_kernel" / "model.py"
        if path.is_file():
            refs[f"aka13:{name}"] = shingles(path.read_text(errors="replace"))
    return refs


def _load(src: str, name: str):
    mod = types.ModuleType(name)
    mod.__file__ = f"<{name}>"
    exec(compile(src, mod.__file__, "exec"), mod.__dict__)  # noqa: S102 - trusted dataset references
    return mod


def _tensors(o):
    import torch  # noqa: PLC0415

    if isinstance(o, torch.Tensor):
        yield o
    elif isinstance(o, (list, tuple)):
        for v in o:
            yield from _tensors(v)
    elif isinstance(o, dict):
        for v in o.values():
            yield from _tensors(v)


def meta_run(src: str, name: str) -> dict:
    import torch  # noqa: PLC0415
    from torch.utils._python_dispatch import TorchDispatchMode  # noqa: PLC0415
    from torch.utils.flop_counter import FlopCounterMode  # noqa: PLC0415

    import count as C  # noqa: PLC0415

    mat_ops = set(torch.utils.flop_counter.flop_registry.keys())

    class MatCalls(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.calls = Counter()

        def __torch_dispatch__(self, func, types_, args=(), kwargs=None):
            if func.overloadpacket in mat_ops:
                self.calls[func.overloadpacket.__name__] += 1
            return func(*args, **(kwargs or {}))

    mod = _load(src, name)
    with torch.device("meta"):
        torch.manual_seed(0)
        init = list(mod.get_init_inputs() or [])
        model = mod.Model(*init)
        inputs = list(mod.get_inputs())
    inputs = [x.to("meta") if isinstance(x, torch.Tensor) else x for x in inputs]
    model = model.to("meta") if isinstance(model, torch.nn.Module) else model
    nbytes = sum(t.numel() * t.element_size() for t in inputs if isinstance(t, torch.Tensor))
    params = list(model.parameters()) + list(model.buffers()) if isinstance(model, torch.nn.Module) else []
    nbytes += sum(p.numel() * p.element_size() for p in params)
    fc, cnt, mc = FlopCounterMode(display=False), C.Count(mat_ops), MatCalls()
    with torch.device("meta"), torch.no_grad(), fc, cnt, mc:
        out = model(*inputs)
    outs = list(_tensors(out))
    nbytes += sum(t.numel() * t.element_size() for t in outs)
    fdt = sorted({str(t.dtype).replace("torch.", "") for t in inputs + params
                  if isinstance(t, torch.Tensor) and t.dtype.is_floating_point})
    low = bool(fdt) and all(d in ("float16", "bfloat16") for d in fdt)
    mat = float(fc.get_total_flops())
    t = {"hbm": nbytes / HBM, "mat": mat / (MAT16 if low else MAT32), "vec": cnt.vec / VEC, "sfu": cnt.sfu / SFU}
    b = max(t, key=t.get)
    return {"bytes": float(nbytes), "mat": mat, "vec": cnt.vec, "sfu": cnt.sfu, "bound": GROUP[b],
            "tsol_us": max(t.values()) * 1e6, "ops": dict(cnt.ops), "mat_calls": dict(mc.calls), "fp_dtypes": fdt,
            "in_shapes": [list(x.shape) for x in inputs if isinstance(x, torch.Tensor)][:6],
            "out_shapes": [list(x.shape) for x in outs][:4], "n_params": sum(p.numel() for p in params)}


def _alarm(signum, frame):
    raise TimeoutError(f"meta run over {TIMEOUT_S}s")


REFS: dict[str, set[int]] = {}


def scan(line: str) -> dict:
    import decontam  # noqa: PLC0415

    row = json.loads(line)
    lab, meta = row["label"], row.get("metadata") or {}
    src = lab["reference"]
    rec = {"task_id": lab["task_id"], "pipeline": lab.get("pipeline") or meta.get("pipeline"),
           "difficulty": meta.get("difficulty"), "family": meta.get("family"), "entrypoint": lab.get("entrypoint"),
           "has_seed": bool(lab.get("seed_code")), "seed_latency_ms": lab.get("seed_latency_ms"),
           "fp64": bool(FP64.search(src)) or bool(FP64.search(lab.get("seed_code") or "")),
           "ref_sha": hashlib.sha256(re.sub(r"\s+", " ", src).strip().encode()).hexdigest()[:16]}
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(TIMEOUT_S)
    try:
        rec.update(meta_run(src, "ref"), meta_ok=True)
    except BaseException as exc:  # noqa: BLE001 - every failure is a recorded outcome
        rec.update(meta_ok=False, error=f"{type(exc).__name__}: {str(exc)[:300]}")
    finally:
        signal.alarm(0)
    psrc, changed = perturbed_source(src)
    rec["perturb_consts"] = changed
    if changed:
        signal.alarm(TIMEOUT_S)
        try:
            p = meta_run(psrc, "ref_p")
            rec.update(perturb_ok=True, perturb_in_shapes=p["in_shapes"], perturb_tsol_us=p["tsol_us"])
        except BaseException as exc:  # noqa: BLE001
            rec.update(perturb_ok=False, perturb_error=f"{type(exc).__name__}: {str(exc)[:200]}")
        finally:
            signal.alarm(0)
    rec["drop"] = decontam.reason(rec, src)
    sh = shingles(src)
    best = max(((len(e & sh) / len(e), k) for k, e in REFS.items() if e), default=(0.0, ""))
    rec["shingle_max"], rec["shingle_ref"] = round(best[0], 4), best[1]
    rec["mfma50"] = rec.get("bound") == "MFMA" and rec.get("tsol_us", 0) >= 50
    return rec


def _init():
    import torch  # noqa: PLC0415

    torch.set_num_threads(1)
    sys.path.insert(0, str(COUNT_DIR))
    REFS.update(eval_refs())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default=str(DATA / "converted/datasets/rl/train_v3.jsonl"))
    parser.add_argument("--out", required=True)
    parser.add_argument("--procs", type=int, default=30)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    lines = [x for x in open(args.train) if x.strip()]
    if args.limit:
        lines = lines[:args.limit]
    n = 0
    with mp.get_context("fork").Pool(args.procs, initializer=_init, maxtasksperchild=200) as pool, \
            open(args.out, "w") as out:
        for rec in pool.imap_unordered(scan, lines, chunksize=8):
            out.write(json.dumps(rec) + "\n")
            n += 1
            if n % 1000 == 0:
                print(f"{n}/{len(lines)}", flush=True)
    print(f"wrote {n} rows to {args.out}")


if __name__ == "__main__":
    main()
