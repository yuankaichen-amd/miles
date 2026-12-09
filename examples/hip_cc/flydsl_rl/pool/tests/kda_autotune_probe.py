"""Time chunk_kda fwd+bwd per sequence length in a fresh process (first call vs repeat).

Run twice against the same TRITON_CACHE_DIR to see whether autotuning is redone per process.
"""

import inspect
import json
import os
import sys
import time

import torch
from fla.ops.kda import chunk_kda

H, D = 64, 128
LENGTHS = [int(x) for x in os.environ.get("PROBE_LENGTHS", "2048,4500,8192,13000,20000").split(",")]


def one(T, dev):
    q = torch.randn(1, T, H, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(1, T, H, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(1, T, H, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    g = (-torch.rand(1, T, H, D, device=dev, dtype=torch.float32) * 0.1).requires_grad_(True)
    beta = torch.rand(1, T, H, device=dev, dtype=torch.bfloat16).requires_grad_(True)
    kwargs = {}
    if "use_qk_l2norm_in_kernel" in inspect.signature(chunk_kda).parameters:
        kwargs["use_qk_l2norm_in_kernel"] = True
    torch.cuda.synchronize()
    t0 = time.time()
    o, _ = chunk_kda(q, k, v, g, beta, **kwargs)
    torch.cuda.synchronize()
    t1 = time.time()
    o.float().sum().backward()
    torch.cuda.synchronize()
    return t1 - t0, time.time() - t1


def main():
    dev = torch.device("cuda")
    out = {"label": sys.argv[1] if len(sys.argv) > 1 else "", "autotune_cache_env": os.environ.get("TRITON_CACHE_AUTOTUNING")}
    t_start = time.time()
    rows = []
    for T in LENGTHS:
        f1, b1 = one(T, dev)
        f2, b2 = one(T, dev)
        rows.append({"T": T, "first_fwd": round(f1, 3), "first_bwd": round(b1, 3), "repeat_fwd": round(f2, 4), "repeat_bwd": round(b2, 4)})
    out["rows"] = rows
    out["total_s"] = round(time.time() - t_start, 2)
    print("PROBE " + json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
