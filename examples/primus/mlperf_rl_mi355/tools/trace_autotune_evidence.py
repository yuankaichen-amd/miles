import gzip, json, sys, collections

for path in sys.argv[1:]:
    tr = json.load(gzip.open(path))
    ev = [e for e in tr["traceEvents"] if e.get("ph") == "X" and "dur" in e]
    kern = sorted((e for e in ev if e.get("cat") == "kernel"), key=lambda e: e["ts"])
    rt = collections.Counter()
    rtn = collections.Counter()
    for e in ev:
        if e.get("cat") == "cuda_runtime" and any(k in e["name"] for k in ("Module", "Launch", "Synchronize")):
            rt[e["name"]] += e["dur"]
            rtn[e["name"]] += 1
    fills = [e for e in kern if "FillFunctor<int>" in e["name"]]
    names = collections.Counter(e["name"][:40] for e in kern)
    gaps = []
    for a, b in zip(kern, kern[1:]):
        g = b["ts"] - (a["ts"] + a["dur"])
        if g > 0:
            gaps.append(g)
    gaps.sort(reverse=True)
    print(path)
    print(f"  kernels {len(kern)}  int-fill (do_bench L2 flush) count {len(fills)} total {sum(e['dur'] for e in fills) / 1e6:.2f}s")
    for n in ("causal_conv1d_fwd_kernel", "causal_conv1d_bwd_kernel", "layer_norm_gated", "_grouped_bf16_persistent_gemm"):
        print(f"  {n}: {sum(c for k, c in names.items() if k.startswith(n[:40]))} launches")
    print(f"  GPU idle gaps: >1s {sum(1 for g in gaps if g > 1e6)} totalling {sum(g for g in gaps if g > 1e6) / 1e6:.1f}s; top5 {[round(g / 1e6, 1) for g in gaps[:5]]}")
    for n, d in rt.most_common(8):
        print(f"  runtime {n}: n={rtn[n]} {d / 1e6:.2f}s")
