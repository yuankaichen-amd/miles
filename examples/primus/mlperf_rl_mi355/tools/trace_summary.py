import gzip, json, sys, collections

path = sys.argv[1]
tr = json.load(gzip.open(path))
ev = [e for e in tr["traceEvents"] if e.get("ph") == "X" and "dur" in e]
ts0 = min(e["ts"] for e in ev)
ts1 = max(e["ts"] + e["dur"] for e in ev)
print(f"{path}\nspan {(ts1 - ts0) / 1e6:.1f}s events {len(ev)}")

gpu = collections.Counter()
cpu = collections.Counter()
for e in ev:
    cat = e.get("cat", "")
    if cat in ("kernel", "gpu_memcpy", "gpu_memset"):
        gpu[e["name"][:90]] += e["dur"]
    elif cat in ("python_function", "cpu_op", "user_annotation"):
        cpu[e["name"][:110]] += e["dur"]

tot_gpu = sum(gpu.values())
print(f"\nGPU busy (sum) {tot_gpu / 1e6:.1f}s")
for n, d in gpu.most_common(12):
    print(f"  {d / 1e6:8.2f}s {n}")

keys = ("autotun", "_bench", "do_bench", "compile", "triton", "jit", "recv", "send",
        "wait", "barrier", "p2p", "step", "adam", "optimizer")
print("\nCPU events matching keywords (inclusive time, top 40)")
sel = [(d, n) for n, d in cpu.items() if any(k in n.lower() for k in keys)]
for d, n in sorted(sel, reverse=True)[:40]:
    print(f"  {d / 1e6:8.2f}s {n}")
