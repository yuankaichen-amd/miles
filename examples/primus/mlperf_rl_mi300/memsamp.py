"""Sample the VRAM in use on every GPU of this node from sysfs, at a fixed rate, into a CSV.

usage: memsamp.py OUT.csv [interval_s]     (runs until killed; one row per sample, MiB per GPU, GPUs by PCI bus)
"""
import glob
import os
import sys
import signal
import time

signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
out = sys.argv[1]
interval = float(sys.argv[2]) if len(sys.argv) > 2 else 0.02
cards = []
for d in sorted(glob.glob("/sys/class/drm/card*/device")):
    used = os.path.join(d, "mem_info_vram_used")
    if os.path.exists(used) and os.path.realpath(d) not in [os.path.realpath(c[1]) for c in cards]:
        bus = os.path.basename(os.path.realpath(d))
        cards.append((bus, d, open(os.path.join(d, "mem_info_vram_total")).read().strip()))
cards.sort()
fds = [open(os.path.join(d, "mem_info_vram_used"), "rb", buffering=0) for _, d, _ in cards]
with open(out, "w", buffering=1 << 16) as f:
    f.write("# total_bytes " + " ".join(t for _, _, t in cards) + "\n")
    f.write("t," + ",".join(b for b, _, _ in cards) + "\n")
    while True:
        t = time.time()
        vals = []
        for fd in fds:
            fd.seek(0)
            vals.append(str(int(fd.read()) >> 20))
        f.write(f"{t:.3f}," + ",".join(vals) + "\n")
        time.sleep(max(0.0, interval - (time.time() - t)))
