---
title: /kb/tools/bench.py, time a candidate against a reference on the GPU
kind: tool
verified: bench_selftest on MI355X (VERIFIED.md)
---

# bench.py

`/kb/tools/bench.py` times two implementations of the same function on the GPU and checks that their outputs
agree. Use it to compare variants of your kernel, or your kernel against the reference, quickly and with a
fair method.

```bash
cp /kb/tools/bench.py scratch/
aka-eval run -f scratch -- python3 scratch/bench.py --model model.py --cand solution/kernel.py
```

`aka-eval run` sends your workspace files to an MI355X; `/kb` is not there, which is why the script is
copied into `scratch/` first.

## Modes

- `--model model.py --cand solution/kernel.py`: KernelBench-style reference (`Model`, `get_inputs()`,
  `get_init_inputs()`); the candidate's `module_fn` (or `--entry NAME`) is called through the same model.
- `--ref a.py:fn --cand b.py:fn --inputs c.py:make_inputs`: any two callables; `make_inputs()` returns one
  argument list or a list of them (one per case).

## Method

- Outputs compared with `torch.testing.assert_close` (`--atol`, `--rtol`, default 1e-2); a mismatch exits 1.
- Timing in rounds of **B C C B** (reference, candidate, candidate, reference), so slow drift in clocks or
  temperature hits both sides equally. `--rounds` (default 2), `--iters` samples per slot (default 25),
  `--warmup` (default 10).
- Each sample writes a 256 MiB buffer first to flush L2, then times one call between CUDA events.
- Reports the median per side and `speedup = median(reference) / median(candidate)`; geomean across cases.
- `--graph` times CUDA-graph replays: the difference from the default mode is the host launch cost
  (`/kb/languages/flydsl/mi355x/launch_cost.md`).
