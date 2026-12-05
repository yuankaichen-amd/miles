---
title: /kb — FlyDSL 0.3.2 on MI355X (gfx950) reference notes for this task
kind: index
scope: kb
gens: [gfx950]
---

# /kb — knowledge map

Read-only reference cards for writing and tuning a FlyDSL kernel on **MI355X (gfx950, CDNA4)**. Open a
card with `Read` only when it is relevant; nothing here is required reading, and nothing here is
graded. The task prompt already carries the MI355X and FlyDSL cheat sheets; these cards are the depth
behind them.

## Your tools, not the cards' tools

You have no GPU and no profiler in this container. The only measurements are:

| Command | What it gives you | Card |
|---|---|---|
| `aka-eval compile` | a syntax check and an import of `solution/kernel.py` under FlyDSL 0.3.2 (no GPU, no kernel launch) | — |
| `aka-eval correctness` | the MI355X correctness verdict against the reference, under the source audit | — |
| `aka-eval performance` | MI355X time per workload against the task's FlyDSL baseline | `common_methodology/profiling/measure_protocol.md` |
| `aka-eval run -f DIR -- CMD` | runs CMD on an MI355X with DIR's files (your own tests, probes, timings) | `tools/bench.md` |
| `aka-eval submit [PATH]` | puts your kernel in `solution/` as the kernel to be graded | — |

There are no hardware counters and no compiler resource report for FlyDSL kernels here. Where a card says
`aka-eval counters`, `rocprof-compute`, `rocprofv3`, `omniperf`, `rocm-smi`, `--save-temps`, `hipcc`, a
forge loop or a driver script, read it as background: reason from the hardware numbers and from
`aka-eval performance` instead. Paths written as `local_knowledge/...` mean `/kb/...`. Some cards link to
cards that are not in this `/kb` (`lever_autotune`, `lever_loop_form`, `lever_cheap_sweeps`,
`lever_edit_surface`, `measure_rocpc_workflow`, `rocpc_profile.py`, `hipkittens`, `framework/`, other
languages); skip those links. Card snippets in HIP C++ show the hardware idea, not FlyDSL syntax: write the
FlyDSL 0.3.2 equivalent (`languages/flydsl/flydsl_cheatsheet.md`).

## Layout

```
/kb/
├── INDEX.md                         ← this map
├── hardware/INDEX.md                # MI355X numbers: execution, LDS, memory, chiplet, MFMA, dtypes, ISA, clocks
├── common_methodology/INDEX.md      # classify the bottleneck, then pick one lever
├── languages/flydsl/                # FlyDSL 0.3.2 API and candidate rules; general GPU notes
│   └── mi355x/INDEX.md              # verified, runnable FlyDSL examples: MFMA layouts, MXFP4, split-K, launch cost
└── tools/bench.md                   # time your kernel against the reference with `aka-eval run`
```

## Start here

| Question | Read |
|---|---|
| "What are the MI355X numbers?" | `hardware/mi350_overview.md` |
| "Which FlyDSL 0.3.2 APIs exist, and what may `kernel.py` do?" | `languages/flydsl/flydsl_cheatsheet.md` |
| "Is it bandwidth- or compute-bound, and what do I change?" | `common_methodology/INDEX.md` → `common_methodology/optimization/LEVERS.md` |
| "LDS bank conflicts on 64 banks" | `hardware/mi350_lds.md` → `common_methodology/optimization/lever_lds_banks.md` |
| "MFMA shapes and data types" | `hardware/mi350_matrix_core.md` → `hardware/mi350_dtypes.md` |
| "Which lane holds which element for an MFMA in FlyDSL?" | `languages/flydsl/mi355x/mfma_layouts.md` |
| "MXFP4 GEMM, bf16 x quantized, split-K, launch cost" | `languages/flydsl/mi355x/INDEX.md` |
| "How do I time my kernel fairly?" | `tools/bench.md` |
| "How noisy is a timing, and when is a speedup real?" | `common_methodology/profiling/measure_protocol.md` |

## Source and license

`hardware/` and `common_methodology/` are the HIP /kb's cards (AMD-AGI/Hyperloom
`src/kernelforge/knowledge/local_wiki/resources` at `8fc5514ae06dbd320d64d3c2524c379b8793d86e`, MIT License,
`/kb/LICENSE`), unchanged. `languages/flydsl/` holds AMD-AGI/AgentKernelArena `755f8e17`
`src/prompts/cheatsheet/{flydsl_cheatsheet.md, gpu_cheatsheet.md}`. `languages/flydsl/mi355x/` and `tools/` are
written for this task and verified on MI355X (`languages/flydsl/mi355x/VERIFIED.md`). This file is written for
this task.
