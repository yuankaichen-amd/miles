# FlyDSL RL from Flash base, no SFT: changes to the v6-cc retrain plan

Status 2026-12-05, 9:00 AM PST. Revision 4 (as launched). Revision 3 was 2026-12-04, 5:30 PM PST.

**Revision 4 changes (Yuankai, 2026-12-05, 8:15 and 8:17 AM PST):**

- **No phase-0 sweep.** Training starts from the 2,247 qualified tasks (`flydsl-pool/sweep-bb01488f7f69.jsonl`).
- **S_task from the roofline cap alone:** S_task = max(2, geomean over cases of baseline / max(t_SOL, 2 µs)). The 36 tasks with no roofline get 4. 288 tasks sit at the floor of 2; quartiles 2.8 / 6.4 / 14.5. Script: `examples/hip_cc/flydsl_rl/make_split.py`.
- **Online filter instead of the sweep filter:** a group whose 8 rewards have std ≤ 0.05 is dropped from the update and the batch is refilled (`CC_GROUP_MIN_STD=0.05`, drop reason `low_std`). The per-step drop rate is logged as `rollout/dynamic_filter/drop_rate`, with `groups_judged` and per-reason counts.
- **Validation split:** 5% stratified over source (A/A2/A3/gemm) × bound class, skipping strata under 20 tasks. That gives 109 validation and 2,138 training tasks; the gemm (15 + 15) and B (4) strata are skipped. The smoke uses a 15-task stratified subset.
- **KB:** the scaled-MFMA fp8 example and its layout text are dropped. A one-line note says fp8 and fp6 use other layouts and must be verified with random scales. The image is `flydsl-cc-rollout:1b5620cb8852`; the verification record is in `/kb/languages/flydsl/mi355x/VERIFIED.md`.
- **Breaker:** `CC_HEALTHY_FLOOR=16`, read from :18370/health directly (32 physical GPUs when full), not from the :18310 relay.
- **Nodes:** the full run uses 24 nodes as 16 trainer (PP 8 × CP 8 × DP 2) + 8 rollout. The 32 grader GPUs cap rollout throughput through the concurrency controller, so the extra nodes go to the trainer. Each 4-hour chunk falls back to 20 (12 + 8, PP 12) when slurm cannot start 24 within 30 minutes. The smoke runs on 12 + 8.

Sections B.2, B.3 and D below still describe the sweep. Where they disagree with the list above, the list wins.

**Goal:** pure RL on FlyDSL kernel writing, starting directly from GLM-5.3-Flash base, with no SFT, no teacher data, no prompt hints and no KL. Raise kernel speed, and teach the model to reach a good kernel sooner, without losing correctness.

**Baseline plan:** the v6-cc FlyDSL retrain plan with the rl-main harness, `rl-main/flydsl-retrain-plan.md` (revision 4.1). It is called "v6-cc" below. Anything not changed here stays as v6-cc has it.

**Blind-design rule (D-1).** The training set, the KB and the curriculum are designed as if aka13 and the AKA v3 eval set did not exist. Their op families, shapes, traces and scores are not used to pick, weight or tune anything on the training side. Their only role in training is a mechanical decontamination filter (B.2). They are evaluated as held-out sets for reporting only.

- Base's aka13 results are cited below only where they set a **harness or capacity limit**: context size, grader load and step time. They never choose tasks, reward targets or KB content.
- Every number used to set a training parameter is re-measured in the phase-0 sweep on the training pool. Where a parameter depends on phase 0, the plan says so.

## A. Decisions

| # | Decision (Yuankai, 2026-12-04) | What the plan now does |
|---|---|---|
| D-1 | No aka13 or v3 op families at any shape. Blind training-side design; aka13 and v3 are held out for eval only. | Exclude those families at every shape and dtype (B.2). Remove all tailoring that came from aka13: the gemm ≈ 40% share, the aiter-shape gemm tasks, Opus-based reward targets, and the aka13-based curriculum and D4 triggers. Pool shares revert to v6-cc's training-side rule. All training controls and checkpoint selection use a held-out split of the training pool (C). |
| D-2 | Pure RL, no prompt hints | Done. Train and eval prompts are v6-cc's, with no lines added. |
| D-3 | Reward: 0.25·correct + 0.75·clipped log-speedup | B.3. |
| D-4 | Gradual shortening with no hard jumps | A ratcheted clock plus a ramped, gated call bonus (B.4). |
| D-5 | Hard stop at 128K; no training through compaction | Each episode is one sample of at most 128K. At the limit the episode ends and is graded on its best and final kernels. Compaction is off in training. |
| D-6 | KL off | KL coefficient 0. Drift is handled by stop rules on training-pool metrics (C). |
| D-7 | At most 4 MI355X nodes (32 GPUs) for graders | Start at concurrency 96, with a utilization controller that never drops below 64. Queue estimate in B.6. |
| D-8 | No base re-eval before step 0 | No base eval is run before step 0. The existing base aka13 numbers (uncapped, 256K) are the aka13 reference. For v3, see open item O-3. |
| KB | Split-K, the launch cost and the timing script go in the KB, written as general FlyDSL and MI355X reference material, with nothing in the prompt | B.5. This settles the earlier open question; my call to leave them out is overridden. |

**v6-cc items that this plan settles:**

- **Call cap (D10/D12):** no call cap in training beyond a 200-call hang guard. The clock in B.4 controls length.
- **D9:** no truncation. Best-kernel grading stays (`CC_TRACK_BEST=1`, existing).
- **D14:** option (a). One AKA-protocol grader, and the same `aka_flydsl` executor serves the `aka-eval run` tool.
- **Serving:** mem fraction 0.8 for eval engines.
- **D11:** replaced by the B.3 reward.
- **0.3.2 fallbacks A and B:** moot. Base imports none of the removed APIs. The removed-API error rate is still logged.
- **D4 (teacher data):** no. Pure RL.
- **D2:** start from base, not SFT-EOT 49.
- **D6:** KL stays off.
- **D1 and D3:** kept.

## B. Changes from v6-cc

### B.1 Starting checkpoint

- The HF model is `models/GLM-5.3-Flash-bf16`. There is no reference model, since KL is off.
- v6-cc's SFT-EOT-specific stage-1 gates become monitoring only: the removed-API rate, and whether ≥ 90% of episodes write `kernel.py`.

### B.2 Task pool (blind)

- **Source.** `train_v3.jsonl` (18,404 rows), with v6-cc's cleanup exclusions, the fp64 scan and the 0.3.2 validation applied. The 33 extra AKA torch2flydsl tasks and the aiter-shape gemm tasks from the last revision are **removed**. They came from the AKA suite and from the aka13 gemm analysis.
- **Decontamination (stricter than v6-cc §4.3).** `dedupe_vs_aka.py` drops every train_v3 row whose target operator belongs to an aka13 or v3 operator family, **at any shape or dtype**. v6-cc kept other variants of a family; this plan does not. The shingle and aten-sequence checks stay as they are.
  - **What counts as a family.** A family is the operator a task implements, normalized across dtype, quantization and fusion suffixes. Examples: all `gemm_*` standalone GEMMs including a16w16, all fused-MoE and MoE-sorting variants, all RoPE variants, RMS/layer norm, softmax, and the attention, conv and state-space operators in v3 §4.2.
  - **Composite tasks stay.** A model block whose target is the whole block, such as Linear + GELU or an MLP, is kept even though it contains a matmul.
  - **Size is unknown until the script runs.** Removing standalone GEMM, norms, softmax and attention could cut a large share of train_v3. The script reports counts by family before anything is built (open item O-1).
- **Phase-0 sweep.** Base runs on about 2,500 tasks, stratified by pipeline × difficulty × bound class, 4 samples each, at the step-0 training limits (128K hard stop, 3,600 s graded clock). This is the training-task filter, not an eval.
  - **Keep** tasks with a reward std above 0.05 under the B.3 reward. Because the reward pays for speed, a task can be correct on all 4 samples and still give signal, so v6-cc's "1–3 of 4 accepted" rule is dropped.
  - **Hold out** 5% of the kept tasks, stratified, as the **training-pool validation split** (C).
  - **Log** the timing-noise pairs, per-family check and call use, the 128K-stop rate, and grader seconds per episode.
- **Pool rules (v6-cc's, which came from the HIP training-pool analysis, not from aka13):**
  - at least 15% MFMA-bound tasks with SOL ≥ 50 µs;
  - at most 20% B tasks;
  - no fp64.
  - The gemm ≈ 40% target is dropped.
- **Curriculum.** Tasks are sampled uniformly from the filtered pool, with no difficulty schedule. The only curriculum is the shortening schedule in B.4.

### B.3 Reward (D-3)

Let σ(s) = clip((log s − log s₀) / (log S_task − log s₀), 0, 1), where s is the geomean speedup of the best checked kernel or the final kernel, whichever is higher.

- **A tasks (from scratch):** r_task = 0.25·correct + 0.75·correct·σ(s), with s₀ = 0.1. An incorrect kernel scores 0.
- **B tasks (optimize from a working seed):** r_task = correct·σ(s), with s₀ = 1. There is no correctness floor, because the copied seed is already correct.
- **S_task** is a per-task target, set once from the phase-0 sweep and then frozen: S_task = max(2, 2 × the best phase-0 speedup on that task), capped by a roofline estimate where one exists. It uses no Opus or eval data. The raw `max(0, 1 − 1.05/s)` score is logged alongside.
- **Penalties:**
  - −0.2 for invalid output: degenerate repetition, a bundle over 4 MiB, an anti-cheat reject, or a CUDA-graph capture failure.
  - −0.02 per 16K output-cap hit, at most −0.1 per episode.
- **Shortening bonus:** see B.4.
- **Rationale.** The log scale gives an even gradient from "correct but slow" to the per-task target, so that tasks with very large speedups don't swamp the rest. The 0.25 floor on A tasks separates a correct-but-slow kernel from a wrong one.

### B.4 Shortening schedule (D-4)

There are two levers. Both move a little at each step, and neither ever jumps.

1. **Ratcheted wall clock (graded, not dropping).**
   - The clock starts at T₀ = 3,600 s, which matches the eval limit.
   - It moves toward T_min = 1,800 s by at most 0.5% per step, about 18 s at the start. It moves only on steps where the rolling 4-step mean task reward on the training-pool validation split is at least 0.97 × its best over the trailing 20 steps. Otherwise the clock holds; it never moves back up.
   - An episode that hits the clock is graded on its best and final kernels, so a tighter clock lowers reward gradually rather than zeroing whole episodes.
   - Reaching T_min takes at least about 140 advancing steps. T_min is a floor, not a target, and the step-60 review can stop the ratchet.
2. **Ramped, gated call bonus.**
   - r_eff = λ(k) · (1 − min(calls, 200) / 200).
   - λ(k) rises linearly from 0 at step 0 to 0.05 at step 50, then stays at 0.05.
   - The bonus applies only to episodes whose r_task is within 0.05 of the best in their group of 8. So, of two equally good episodes, the shorter one wins, and no amount of shortening can outweigh a real speed gain.
   - Calls are used rather than tokens because calls drive both rollout time and cumulative context. The fixed 128K hard stop (D-5) caps context.
- **Training limits:**
  - 128K context with a hard stop;
  - the 16K output cap per call, the 16K tool-output cap, and the 1,800 s Bash cap with background tasks off (all existing);
  - unlimited checks (`CC_CHECKS_UNLIMITED=1`), with the 200-call hang guard.
- **Eval limits:** v6-cc's, unchanged: no call cap, 3,600 s graded, 256K. The mismatch with the 128K training stop is accepted. Eval reports the 128K-equivalent result too, from the per-call context log.

### B.5 Knowledge base (D-2 and the KB decision)

These are general FlyDSL 0.3.2 and MI355X (gfx950) reference entries. Each is a short explanation plus a minimal kernel or script that passes the grader on synthetic shapes: powers of two and a few odd sizes, none taken from aka13 or v3. **Nothing in the prompt points at them**; the model finds `/kb` on its own, next to the FlyDSL docs the harness already mounts.

1. **Scaled FP4/FP8 MFMA 16x16x128** (`mfma_scale_f32_16x16x128_f8f6f4`): operand packing, the e8m0 scale operands, and one working tile.
2. **bf16 MFMA after dequant:** dequantize FP4/FP8 to bf16 in registers or LDS, then run the bf16 16x16x32 MFMA.
3. **Accumulator and fragment layouts:** which lane holds which A, B and C element, for both instructions, with a store-back example.
4. **Split-K reduce:** splitting K across workgroups, with an atomic version and a two-pass version, and the general occupancy rule for when it pays: fewer output tiles than CUs (256 on MI355X).
5. **Launch cost:** the per-call host overhead of `@flyc.jit` dispatch, measured fresh on MI355X with an empty-kernel micro-benchmark rather than taken from any eval trace, and ways to cut it: fusing launches, and the cheapest launch path.
6. **`/kb/tools/bench.py`**, with a short entry: it times a candidate against a reference callable per input case using the harness's timing method (warmup, fresh processes, B C C B order), and prints seconds and the speedup.

**Leak checks (v6-cc §4.3 step 3, kept):** grep the built `/kb` for every aka13 and v3 operator name and for distinctive baseline lines, and use no eval shapes in the examples. Residual: the choice of these topics was partly prompted by earlier aka13 trace reading. Yuankai has accepted that by deciding the topic list. The entries themselves are written as ISA and runtime reference, not as task lessons.

### B.6 Rollout, graders and step time (D-7)

- **Grader fleet:** 4 MI355X nodes, 32 GPUs, on non-preemptible QoS if available. Otherwise a resubmit watcher, because the re-eval was preempted 5 times.
- **Per-episode grader load** (capacity estimate from base's aka13 runs, re-measured in phase 0):
  - about 28 runs, 6 correctness checks and 4 performance checks, plus the final grade of the best and final bundles;
  - about 560 GPU-seconds per episode in total.
- **Concurrency:** 96 at the start, which is one step's batch (12 × 8). A controller lowers it, never below 64, whenever measured grader utilization over the last hour exceeds 0.75.
- **Rollout and trainer:** staleness 4, fully async, as in rl-main.
  - 8 rollout nodes as in rl-main. That is 12 episodes per TP8 engine at 128K, well under the 24–32 per engine that v6-cc found safe.
  - The trainer stays at 12 nodes (PP12 × CP8). Samples are at most 128K, in one segment.
- **Grader queue estimate.** From a discrete-event simulation with 32 GPUs, these request counts, and service times of run p50 2.5 s, correctness p50 9 s / p90 25 s, and performance p50 43 s / p90 161 s:

| Concurrency | Mean episode length | Grader utilization | Queue wait p90 | Queue wait p99 |
|---:|---:|---:|---:|---:|
| 96 | 2,640 s (base's aka13 median) | 0.72 | about 0 s | about 9 s |
| 96 | 2,000 s | 0.97 | 81 s | 165 s |
| 80 | 2,000 s | 0.81 | 4 s | 24 s |
| 64 | 1,500 s | 0.85 | 15 s | 50 s |
| 128 | 2,640 s (v6-cc's concurrency) | 0.97 | 132 s | 196 s |

  - If checks per episode stay fixed while episodes shorten, the controller ends up at about 64–80. If checks fall in step with calls, as is likely, load stays flat and 96 holds.
  - The table excludes eval grading. Eval checks run at low priority on the same 32 GPUs, so eval wall time stretches rather than slowing training.
- **Step time.** About 45–70 minutes at the start. 96 concurrent episodes of about 2,600 s give one batch per about 45 minutes of rollout, plus tail and staleness effects. It should fall as the clock ratchets down. Re-measure in the smoke run. rl-main took 49 minutes per step with about 967 s episodes at concurrency 128.

## C. Metrics, alarms and checkpoint selection

All training controls and stop rules use **training-pool metrics**, chiefly the 5% validation split, evaluated every 10 steps, 4 samples each. aka13 (13 × 4, every 40 steps) and v3 (sel33 × 4 every 20 steps, qualified 62 × 4 at the end) are **reported only**. They do not move the clock, the bonus, the pool or checkpoint selection.

| Metric (training side unless marked) | Use |
|---|---|
| Validation-split mean r_task | Drives the clock ratchet. A drop of 0.05 below its best on 2 consecutive evaluations means stop and ship the best validation checkpoint |
| Validation correct rate | A drop of more than 10 points from step 0 means stop |
| Output tokens per call (median) and 16K cuts per call | +50%, or cuts above 0.12 per call, means stop. With KL off this is the main drift guard (the HIP run went from 1,390 to 2,313 tokens per call and from 0.06 to 0.19 cuts per call) |
| Calls per episode, time to best kernel, 128K-stop rate, clock-stop rate | Shortening progress. A clock-stop rate above 1.5 × step 0 pauses the ratchet |
| Performance checks per episode, time to first measurement | −30% checks or +50% time means review (the HIP iteration-77 signature) |
| Share of MFMA-bound validation tasks whose final kernel uses MFMA (any, and scaled); `/kb` entry opens | Progress metrics only |
| Grader utilization, queue p90, timing noise | Utilization drives the concurrency controller. Queue p90 above 60 s or timing noise above 5% means review |
| **Held-out (report only):** aka13 score, correctness and gemm speedup against base's existing 0.446 / 48 of 52 / 2.13×; v3 sel33 and 62 × 4 scores; the removed-API rate | Reported each eval. They trigger nothing |

## D. Before step 0

1. Run `dedupe_vs_aka.py` with the any-shape family rule, and review the family counts (O-1).
2. Write and grader-verify the six KB entries and `bench.py`, then run the leak grep (O-2).
3. Run the phase-0 sweep on base at the step-0 training limits. It produces the filter, the S_task values, the validation split, grader load and the 128K-stop rate.
4. A 128K long-sample memory check on the trainer.
5. A 5-step smoke run checking the reward terms, the clock and bonus schedules, the concurrency controller, grader queue and step time.

## E. Remaining open items

| # | Item | My call (Yuankai can override) |
|---|---|---|
| O-1 | How much of train_v3 survives the any-shape family exclusion, especially if it removes most standalone GEMM and so leaves few MFMA-bound tasks for the ≥ 15% rule | Run the script first. If the MFMA-bound share falls below 15%, ask whether to accept a lower share. **No eval-derived tasks are added to make it up.** |
| O-2 | Owner of the KB entries (G1). This blocks phase 0 | Needs a name |
| O-3 | v3 has no base number, and D-8 rules out a pre-step-0 eval | Run base on v3 62 × 4 on the eval engines in parallel once training has started. This doesn't delay step 0, and it gives the comparison point. Otherwise accept step 20 as the first v3 point |
| O-4 | Whether the phase-0 sweep counts as a "base re-eval" under D-8 | Treated as allowed: it runs on training tasks and is required for the filter and S_task |
| O-5 | Compute: 12 trainer and 8 rollout useocp nodes, plus 4 Crusoe MI355X grader nodes | Needs allocation and approval |
| O-6 | The 128K hard stop may end many episodes early. On aka13, base compacted at 145–161K in 42 of 52 episodes, a harness-feasibility signal only | Accept it, since episodes are graded on their best kernel. Phase 0 measures the stop rate on the training pool. If it is above 50%, report before step 0 rather than raising the limit |
