"""GPU-time breakdown of a trainer_prof chrome trace: kernel time by category, communication, and idle.

usage: python3 trace_breakdown.py trace.json.gz [--top 25]
Categories are regexes over kernel names; "idle" is the window minus the union of all kernel intervals.
"""

import argparse
import gzip
import json
import re
from collections import defaultdict

CATS = [
    ("rccl", r"nccl|rccl"),
    ("moe_grouped_gemm", r"grouped|gmm|GroupedGemm|turbo.*gemm|ck_tile.*Grouped"),
    ("gdn_fla", r"chunk_|fused_recurrent|gated_delta|causal_conv|conv1d|l2norm|fla_|_fwd_kernel_o|_bwd_kernel|kkt|solve_tril|wy_|recompute_w_u|chunk_local|fused_gdn|norm_gate"),
    ("attention", r"flash|fmha|attn|aiter.*mha|_attn_"),
    ("dense_gemm", r"Cijk|gemm|Gemm|hipblaslt|matmul"),
    ("moe_permute_router", r"permute|unpermute|sort|topk|router|moe_|histogram|scatter|gather|index_|cumsum"),
    ("norm_rope_act", r"rmsnorm|RMSNorm|layernorm|rope|rotary|swiglu|silu|gelu|softmax"),
    ("copy_memset", r"[Cc]opy|memset|Memset|memcpy|Memcpy|fill"),
    ("cross_entropy_logprob", r"cross_entropy|log_softmax|logsumexp|vocab"),
]


def cat_of(name):
    for c, rx in CATS:
        if re.search(rx, name):
            return c
    return "other_elementwise"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    p.add_argument("--top", type=int, default=25)
    a = p.parse_args()
    with gzip.open(a.trace) as f:
        tr = json.load(f)
    ev = [e for e in tr["traceEvents"] if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    if not ev:
        print("no kernels")
        return
    t0 = min(e["ts"] for e in ev)
    t1 = max(e["ts"] + e["dur"] for e in ev)
    by_cat = defaultdict(float)
    by_name = defaultdict(lambda: [0.0, 0])
    streams = defaultdict(float)
    for e in ev:
        c = cat_of(e["name"])
        by_cat[c] += e["dur"]
        by_name[e["name"][:110]][0] += e["dur"]
        by_name[e["name"][:110]][1] += 1
        streams[e.get("tid")] += e["dur"]
    # union of intervals (any stream) and of compute-only (non-rccl) intervals
    def union(evs):
        iv = sorted((e["ts"], e["ts"] + e["dur"]) for e in evs)
        tot, cs, ce = 0.0, None, None
        for s, en in iv:
            if cs is None or s > ce:
                if cs is not None:
                    tot += ce - cs
                cs, ce = s, en
            else:
                ce = max(ce, en)
        return tot + (ce - cs if cs is not None else 0)

    wall = t1 - t0
    busy = union(ev)
    comp = union([e for e in ev if cat_of(e["name"]) != "rccl"])
    print(f"window {wall / 1e3:.1f} ms; any-kernel busy {busy / wall:.1%}; non-RCCL busy {comp / wall:.1%}; idle {1 - busy / wall:.1%}")
    tot = sum(by_cat.values())
    print("category | ms | % of kernel time | % of window")
    for c, v in sorted(by_cat.items(), key=lambda x: -x[1]):
        print(f"{c} | {v / 1e3:.1f} | {v / tot:.1%} | {v / wall:.1%}")
    print(f"\nstreams (tid: busy ms): " + ", ".join(f"{k}:{v / 1e3:.0f}" for k, v in sorted(streams.items(), key=lambda x: -x[1])[:6]))
    print(f"\ntop {a.top} kernels: ms | calls | category | name")
    for n, (v, k) in sorted(by_name.items(), key=lambda x: -x[1][0])[: a.top]:
        print(f"{v / 1e3:.1f} | {k} | {cat_of(n)} | {n}")


if __name__ == "__main__":
    main()
