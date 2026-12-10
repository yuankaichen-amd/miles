# Why the GLM-5.3-Flash base is correct but slow on AKA 1.0.0 FlyDSL

Behavioural analysis of the 235 graded base-model episodes from the AKA 1.0.0 FlyDSL eval
([aka-1.0.0-base-eval-results.md](aka-1.0.0-base-eval-results.md)): 231 correct, geomean speedup 1.12x. Compared
against Claude Opus 5.5 on the AgentKernelArena v0 leaderboard ([aka-1.0.0-base-vs-opus.md](aka-1.0.0-base-vs-opus.md)):
1.33x on the 55 shared tasks.

AKA eval tasks are held out, so the findings and recommendations below are about general agent behaviour and
training signals. They are not shapes or tunings to copy into training data.

## Summary

1. **Correctness is mostly inherited.** These are optimize-mode tasks. `solution/` starts as a copy of the correct
   FlyDSL baseline. In 209 of 235 episodes, the model's first performance check runs on the unchanged copy, and
   the median first speedup is 1.00. The model keeps that starting point correct: 4 of 888 compiles fail, and it
   ships its best grader-measured kernel, not its last one. So 231 of 235 says more about not breaking a working
   kernel than about writing one.
2. **It measures and acts, but in small, safe steps, and then stops early.** It runs a median of 3 grader
   performance checks and 13 of its own GPU timing scripts per episode. 54% of its later performance checks beat
   its best so far, with a median gain of 7% per improving step. But the median episode tests only 2 new passing
   kernels, makes its first edit after 17 minutes, and exits with 15.6 of 60 minutes unused. In 68% of episodes,
   the last messages give remaining time or risk as the reason to stop. Only 9 episodes reach the wall clock.
3. **It tunes rather than redesigns.** In 43% of GEMM episodes (47 of 109), the only change is to launch-table
   rows or constants: tile sizes, split-K, and stage counts per M band. Those episodes score the same as GEMM
   episodes that edited kernel code (1.164x vs 1.146x). Across all tasks it consistently names the structural
   change it thinks is needed (deeper pipelining, a persistent kernel, a merged split) and then declines to try
   it.
4. **The gap with Opus is breadth, not peak.** Opus speeds up 98% of test cases and makes every case faster on
   45 of 51 tasks; its median worst case is 1.068x. The base speeds up 77% of cases (50% by more than 5%), makes
   every case faster in 33% of episodes, and has a median worst case of 0.995x. Its median best case is 1.29x, so
   it finds real wins on some shapes but leaves the rest at baseline. That fits config tuning, not structural
   change.
5. **More budget alone would not close the gap.** On the 21 shared tasks that Opus finished within 60 minutes, it
   still reaches 1.187x against the base's 1.084x. The base does not use the budget it already has. Its longest
   episodes score worst: by wall-time quartile, 1.142x for the shortest down to 1.09x for the longest.

## Data and method

- Base: one graded episode per (task, sample) from `/shared_inference/yuankach/glm53/hip-cc/phase0/aka-1.0.0-eval/base/{a,b}/episodes.jsonl`
  (235 of 527 rows; the rest are ungraded retries), joined to `agent_episodes.jsonl` for `log_dir`. Per
  episode: `events.jsonl` (compile, check, `run`, and `best` events with kernel hash and grader reply),
  `stream.jsonl` (the full Claude Code transcript), `workspace.diff`, and the final grade's `per_case`.
- Harness: a 60-minute wall clock, uncapped compile, correctness, and performance checks, and `aka-eval run`
  for the model's own scripts on the GPU. The runner keeps the best grader-measured kernel.
- Opus: `v0/data.json` from the leaderboard. **It has no trajectories or kernels.** For each task it has
  correctness, speedup, `agent_duration_s`, `cost_usd`, and per-case counts (`faster_cases`, `regressions`,
  `worst_speedup`). So the Opus side is about outcomes only; no Opus behaviour is observed directly.
- Scripts, all light JSON parsing on the login node: `/home/yuankach/base-opt-analysis/{index,parse,agg,agg2,agg3,taxo}.py`.
- Caveats: "Stop language" and the optimization categories come from regex over the transcripts and diffs, so
  they are approximate. Two `workspace.diff` files were cut off at 2 MB by scratch files.

## How it spends turns and time

Per episode, median (mean):

| | Value |
|---|---|
| Wall time used | 44.4 min (43.9); 55% of episodes exit with ≥15 min left, 4% reach the wall-clock final round |
| Model calls / output tokens | 59 (65) / 66.6K (73.5K) |
| Thinking text | 128K chars. Reasoning is never empty. |
| Compile checks | 3 (3.8); 4 of 888 failed |
| Correctness checks | 4 (4.2); 205 of 978 failed |
| Performance checks (grader) | 3 (3.1) |
| Own GPU scripts (`aka-eval run`) | 13 (16.4) |
| Passing kernels after the baseline | 2 (2.3) |

How wall time splits: model generation 39%, grader checks 34% (a performance check takes about 110 s), the
model's own GPU runs 11%.

Timeline, as medians: first performance check (on the unchanged baseline) at 5 min, first edit to `solution/` at
17 min, best kernel reached at 36 min, last edit at 36 min, exit about 1 minute after the last performance check.

Every episode ends with the agent exiting on its own (`hip_cc_stop = exit`). None hit a check cap. Only 9 were
pushed into the final round by the wall clock.

Best grader-confirmed speedup so far, as geomean over the correct episodes:

| Minute | 10 | 20 | 30 | 40 | 50 | 60 |
|---|---|---|---|---|---|---|
| Speedup | 1.00 | 1.02 | 1.06 | 1.10 | 1.11 | 1.12 |

Most of the gain arrives between minutes 20 and 40, then it flattens because the model stops.

## Does it act on performance feedback?

Yes. Of 494 performance checks after the first in an episode, 267 (54%) beat the best so far by more than 1%,
84 (17%) regressed by more than 1%, and 143 were within 1%. 180 of the 235 episodes improve at least once. It
almost never ships a regression: in all but 6 episodes, the graded speedup is within 2% of the best performance
check. It often reverts after a regression:

> "Grader disagrees (m256 regressed to 0.916x) — in-harness small-M numbers are unreliable. Reverting to the
> 1.142x state." (gemm_a16w16, minute 46)

Each improving step is small: median 1.073x, p75 1.144x. Big jumps are rare because the changes are local.

28 episodes (12%) end with no grader-confirmed gain and a final speedup within 3% of baseline. In 17 of those,
the grader's performance checks timed out (see Harness confounders).

## What it optimizes

GEMM accounts for 109 of the 235 episodes. The typical diff swaps rows in the per-M dispatch table: block
M/N/K, split-K, stages, and wave layout. The kernel source stays untouched.

| GEMM episodes | n | Geomean |
|---|---|---|
| Launch table or constants only (≥95% of changed lines) | 47 | 1.164 |
| Kernel code changed | 61 | 1.146 |

Outside GEMM, it does edit code (median 134 changed solution lines). Common edits: next-row or next-tile
prefetch, a lighter block reduction (fewer barriers, LDS partials), vectorized loads and stores, bf16
intermediates instead of f32, and rewriting a small secondary kernel such as a split-K reduce or a merge.
Grouping diffs by keyword gives a rough signal: episodes whose diffs add pipelining or prefetch (64) or touch
MFMA code (48) average 1.14x, against about 1.11x for the rest. Reduction restructuring and intermediate
precision changes do not stand out. Unrolling is rare (7). These groups overlap and are confounded with op
family, so treat them as weak signals.

The clearer signal is what it declines. Most episodes name a structural lever and then defer it:

> "Remaining headroom is structural (large-M cases run at ~50% of HBM peak; would need a deeper async pipeline
> rewrite, too risky for the time left), so I stopped editing well before the deadline." (gemm, minute 43)

> "Bigger structural ideas (stream-K/persistent kernel to erase the 1.78-wave tail …) are noted in
> `scratch/NOTES.md` but were out of reach in the remaining budget." (gemm, minute 36)

> "only full 16KB d-group contiguity (whole-page CTAs) unlocks ~10 TB/s, which needs a full restructure I can't
> safely complete in the remaining time. Let me instead check the reduce kernel's cost — a cheap isolated win"
> (paged attention, minute 21)

> "With ~29 min left, let me do a final compliance review of my changes rather than risky restructuring"
> (paged attention, exits at minute 33 with 1.079x)

### What Opus does differently

Without Opus trajectories, the comparison comes from outcomes:

| | Opus 5.5 (51 correct of 55 tasks) | Base (210 correct episodes on those tasks) |
|---|---|---|
| Share of test cases faster than baseline | 98% | 77% (50% by more than 5%) |
| Tasks or episodes with every case faster | 45 of 51 (88%) | 69 of 210 (33%) |
| Median worst-case speedup | 1.068 | 0.995 |
| Agent time, median | 65 min (31 of 55 over 60 min; limit 120) | 44 min (limit 60) |
| Correctness | 92.7%; 3 rejected for runtime patching, 1 failed validation | 99.5% |

Opus lifts every shape at once, which suggests kernel-level changes rather than per-shape config choices. It also
takes more correctness risk: all four of its misses are tasks the base solves. Within Opus, longer runs help
(correlation of agent time with log speedup is +0.33). The base shows the opposite: episodes that finish with more
unused time score slightly higher (correlation +0.18).

## Failure modes

- **Keeping the reference structure.** The model treats the vendored baseline as fixed and edits around it: it
  tunes configs, adds prefetches, and rewrites helper kernels. This is the main limit on its speedups.
- **Timidity, mostly about time rather than errors.** 159 of 235 episodes give time or risk as the reason to
  stop in their last messages, and 123 of those still had at least 10 minutes left, about five performance
  checks. Correctness failures do not change the outcome much: geomean 1.124x with 0 failures, 1.105x with 1, and
  1.12x with 2 or more. After a failed correctness check, the next check passes 91 times and fails 103 times; it
  keeps fixing rather than giving up, and reverts to the baseline piece when a redesign won't pass.
- **Perf feedback is read correctly, but its own measurements are often miscalibrated.** It treats ±1–2% as
  noise and banks only grader-confirmed gains. But 96 episodes (41%) spend effort reconciling their own timing
  scripts with the grader: cache flushes, graph replay, cold versus warm L2. Several improvements predicted by
  their own sweeps did not hold up under the grader: "my sweep overstated it". This costs iterations rather than
  causing wrong submissions.
- **Tool misuse is rare.** 18 `eval_denied` events and 2 `rejected` checks across 235 episodes. Compile errors
  are almost absent.
- **Reasoning length does not predict outcome.** By thinking-length quartile, geomean speedup is 1.095, 1.132,
  1.139, and 1.116. Longer reasoning does not lead it to bolder changes.

## By op family

| Family | Episodes | Correct | Geomean | Opus geomean | Perf checks | Own runs | Median diff lines | Unused min | Correctness fails |
|---|---|---|---|---|---|---|---|---|---|
| gemm | 109 | 109 | 1.152 | 1.320 | 3.3 | 11.9 | 21 | 16.2 | 0.14 |
| attention | 42 | 42 | 1.115 | 1.325 | 3.4 | 24.9 | 193 | 16.2 | 2.36 |
| normalization | 32 | 31 | 1.043 | 1.105 | 2.2 | 11.2 | 150 | 12.0 | 0.56 |
| state_space | 16 | 14 | 1.112 | 1.451 | 3.1 | 31.2 | 521 | 18.5 | 1.44 |
| moe | 12 | 12 | 1.126 | 1.550 | 2.0 | 19.2 | 69 | 15.0 | 1.17 |
| positional | 8 | 8 | 1.111 | 1.251 | 3.1 | 20.4 | 466 | 17.1 | 2.00 |
| other | 8 | 7 | 1.040 | n/a | 3.2 | 20.4 | 447 | 19.0 | 1.75 |
| activation | 4 | 4 | 1.085 | 1.193 | 3.5 | 20.0 | 248 | 9.0 | 1.00 |
| convolution | 4 | 4 | 1.161 | 1.855 | 1.8 | 6.8 | 136 | 7.1 | 0.50 |

Opus geomeans are per task over its shared tasks, from the existing comparison doc. Per-episode columns are means
except the median diff lines and unused minutes.

- **GEMM**: small diffs, mostly launch tables, rarely fails correctness. Highest base geomean, but still well
  short of Opus.
- **Attention and state space**: the most exploratory families. They have large code diffs, the most own
  profiling runs, and the most correctness failures. Here the model does attempt kernel rewrites, but it accepts
  partial wins (for example, a secondary kernel) and leaves the main loop alone.
- **Normalization**: the weakest family relative to its baseline. The model often concludes early that the kernel
  is bandwidth-bound ("a pure `out = x` copy probe runs at the same time as LayerNorm") and stops. This family
  also has many performance-check timeouts. Opus is closest to the base here too (1.105x), so this family may
  have less headroom in general.
- **MoE and convolution**: few performance checks (2.0 and 1.8). These have the largest Opus margins (1.55x and
  1.86x), consistent with the base not attempting the larger restructuring these ops reward.

## Harness confounders

- 27 episodes had performance checks fail with a transport timeout (120 events, median 900 s each, 7.0 GPU-hours
  in total). They cluster in softmax, moe_sorting, fp4 GEMM, layer_norm, and rms_norm. Those episodes lose
  15 minutes per event and have no speed signal, and they account for 17 of the 28 baseline-equal finals.
  Excluding them would raise the base geomean slightly; it would not change the conclusions.
- The budgets differ: Opus had 120 minutes and the base 60. The 60-minute subset comparison above controls for
  this partly.

## Recommendations (training signals, not task content)

1. **Calibrate stopping.** The model's own estimate of what is too risky for the time left is badly
   conservative: a performance check costs about 2 minutes, and it exits with 15 minutes left. Options: make
   unused budget costly in the RL reward (or reward the best kernel within the budget without a bonus for early
   exit), and test a harness nudge when the agent exits with more than 10 minutes left. The nudge test is cheap
   and shows whether the model has more improvements available.
2. **Reward breadth across cases.** Geomean reward already counts every case, but per-shape config tuning still
   pays well. To push toward structural changes, the training signal could emphasise worst-case or
   median-of-cases speedup. Separately, training trajectories should include ones where the gain comes from
   restructuring (pipelining, fusion, persistent scheduling) rather than parameter sweeps.
3. **Give it a timing tool that matches the grader.** 41% of episodes spend effort working out how the grader
   times kernels. A `run`-side helper that times exactly like the grader would turn that effort into more
   optimization attempts.
4. **Fix the performance-check timeouts** before using this eval or its tasks as an RL signal. In the affected
   families, a missing speed signal looks the same as the model not optimizing.
5. **Compare at the same budget.** Rerun a slice of the base with a 120-minute clock to check prediction 5:
   because it stops on its own, extra time alone should help little.
