# Cross-node RCCL all-reduce for the SaFE smoke test (safe_entry.sh, SAFE_SMOKE=1), started by torchrun on every pod.
# Rank 0 prints the bus bandwidth per message size, comparable with all_reduce_perf's busbw.
import os
import time

import torch
import torch.distributed as dist

torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
dist.init_process_group("nccl")
rank, world = dist.get_rank(), dist.get_world_size()
for mib in (64, 1024, 4096):
    x = torch.ones(mib * 2**20 // 2, dtype=torch.bfloat16, device="cuda")
    for _ in range(5):
        dist.all_reduce(x)
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(20):
        dist.all_reduce(x)
    torch.cuda.synchronize()
    dt = (time.time() - t) / 20
    if rank == 0:
        busbw = mib / 1024 * 2 * (world - 1) / world / dt
        print(f"all_reduce {mib} MiB x {world} GPUs: {dt * 1e3:.2f} ms, busbw {busbw:.1f} GB/s", flush=True)
dist.destroy_process_group()
