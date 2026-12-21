"""Per-step Triton autotune cost from one trainer process's Ray worker log (TRITON_PRINT_AUTOTUNING=1).

Usage: autotune_per_step.py <worker-*.out>
Splits the log at miles' "Timer train end" lines and sums "finished after X s" per kernel within each step.
"""
import collections
import re
import sys

steps = [collections.defaultdict(lambda: [0, 0.0])]
fn = None
for line in open(sys.argv[1], errors="replace"):
    if m := re.search(r"Triton autotuning for function (\w+)", line):
        fn = m.group(1)
    elif fn and (m := re.search(r"finished after ([0-9.]+)s", line)):
        steps[-1][fn][0] += 1
        steps[-1][fn][1] += float(m.group(1))
        fn = None
    elif re.search(r"Timer train end \(elapsed: ([0-9.]+)s\)", line):
        t = re.search(r"Timer train end \(elapsed: ([0-9.]+)s\)", line).group(1)
        steps[-1]["__train_s__"] = [0, float(t)]
        steps.append(collections.defaultdict(lambda: [0, 0.0]))

for i, d in enumerate(steps):
    train = d.pop("__train_s__", [0, float("nan")])[1]
    total_n = sum(v[0] for v in d.values())
    total_s = sum(v[1] for v in d.values())
    top = ", ".join(f"{k} {v[0]}x/{v[1]:.0f}s" for k, v in sorted(d.items(), key=lambda kv: -kv[1][1])[:4])
    print(f"step {i}: train {train:.0f}s  autotunes {total_n} ({total_s:.0f}s)  {top}")
