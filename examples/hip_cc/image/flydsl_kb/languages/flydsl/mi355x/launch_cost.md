---
title: Host launch cost of FlyDSL kernels and how to cut it (FlyDSL 0.3.2, MI355X)
kind: reference
gens: [gfx950]
verified: launch_cost.py on MI355X (table below and in VERIFIED.md)
---

# Launch cost

Every call into a `@flyc.jit` function does host work before the GPU sees anything: bind the arguments to
the signature, build and look up the compile-cache key, pack arguments, then launch each kernel. For a
kernel that runs for tens of microseconds, that host work can be as large as the kernel, and with several
launches per call it adds up. `launch_cost.py` measures it with trivial kernels, so every number is overhead.

Measured on MI355X (FlyDSL 0.3.2, torch 2.11 ROCm), microseconds per call:

| Call | µs per call |
|---|---|
| `@flyc.jit` function, 1 kernel | 20.5 |
| pre-compiled (`flyc.compile`), 1 kernel | 4.4 |
| `@flyc.jit` function launching 4 kernels | 30.2 (7.6 per kernel) |
| pre-compiled, 4 kernels | 13.5 |
| CUDA graph replay, 4 kernels | 10.1 |

So a jit call costs about 20 µs before the first kernel starts, and each extra launch in the same call about
3 µs; pre-compiling removes most of the fixed part.

## Ways to cut it

1. **Pre-compile once, call the compiled function.** `fast = flyc.compile(launch_fn, *args)` runs the
   compile and returns a `CompiledFunction` whose call only packs arguments and launches. Call it with the
   same positional arguments (tensors may change; constexpr values are baked in). Cache it at module level,
   keyed on whatever changes the compiled code (shapes or dtypes you specialize on).
2. **Fewer launches.** Fuse consecutive kernels (e.g. a quantize step into the GEMM prologue, a bias or
   activation into the epilogue, or a split-K reduction into atomics) so one call issues one kernel.
3. **Several kernels from one host entry.** One `@flyc.jit` function that launches k kernels pays the
   per-call cost once; the per-launch part remains.
4. **CUDA graphs** remove the host cost at replay time, if your caller captures graphs; the kernel must then
   avoid host-side work that cannot be captured (synchronizing, allocating, reading values back to the host).

Whether launch cost matters for your kernel: compare the measured per-call time above with the kernel's GPU
time (from `/kb/tools/bench.py`, or its `--graph` mode, which removes launch cost). If they are of the same
order, the launch path is worth working on before the kernel body.
