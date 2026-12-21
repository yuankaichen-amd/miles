"""RCCL bus bandwidth for the collectives the RL run uses: all_reduce, all_to_all (MoE dispatch) and broadcast
(trainer-to-engine weight sync). Launch with torchrun on every node; prints one line per op and size from rank 0."""

import os
import time

import torch
import torch.distributed as dist


def bench(name, fn, nbytes, world, iters=20, warmup=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters
    factor = {"all_reduce": 2 * (world - 1) / world, "all_to_all": (world - 1) / world, "broadcast": 1.0}[name]
    if dist.get_rank() == 0:
        print(f"{name:10s} {nbytes / 2**20:8.0f} MiB  {dt * 1e3:8.2f} ms  busbw {nbytes * factor / dt / 1e9:7.1f} GB/s",
              flush=True)


def main():
    dist.init_process_group("nccl")
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    world = dist.get_world_size()
    for mib in (64, 256, 1024):
        n = mib * 2**20 // 2
        x = torch.ones(n, dtype=torch.bfloat16, device="cuda")
        y = torch.empty_like(x)
        bench("all_reduce", lambda: dist.all_reduce(x), x.numel() * 2, world)
        bench("all_to_all", lambda: dist.all_to_all_single(y, x), x.numel() * 2, world)
        bench("broadcast", lambda: dist.broadcast(x, 0), x.numel() * 2, world)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
