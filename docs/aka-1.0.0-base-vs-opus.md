# AKA 1.0.0 FlyDSL: GLM-5.3-Flash base vs Claude Opus 5.5

Compares our base-model eval ([aka-1.0.0-base-eval-results.md](aka-1.0.0-base-eval-results.md), 235 of 248
graded) with the AgentKernelArena v0 leaderboard entry `claude_code__claude-opus-5-5__high__flydsl__651ca7abf0df`
(http://atlvcryapp01.amd.com:8083/v0/, data from `v0/data.json`, fetched 2026-12-10). The leaderboard is
marked "Internal preview, numbers may change".

## What the leaderboard holds

The page is a static site; all numbers come from `v0/data.json` (11 MB, no auth). Release v0 on MI355X, AKA
commit 50bf68d8 with tasks run at a8666be4. It has 8 agent configs. The FlyDSL one is Claude Code 2.1.294 with
Opus 5.5 at high effort: 224 task results across suites (55 of them in the `flydsl/` suite), 1 repeat per task,
evaluated 2026-11-26 to 2026-12-01, `budget_mode=time`, 7,200 s timeout, up to 3 iterations, $13.70 per task.
Each record has `compiled`, `correct`, `accepted`, `speedup`, `score`, `base_ms`, `opt_ms`, `failure`.

It does not label anything "AKA 1.0.0". 55 of our 62 task ids match its `flydsl/` task ids exactly; the comparison
below uses those 55. Our 7 tasks with no Opus result:
`paged_attention_verify/fp8kv_q16_kv2_d64_p16_ql8`, `paged_mqa_logits/fp4_h32_d128_bs64_verify`,
`gemm_a16w16/n6288_k7168`, `kimi_k31_mla_projection_front/tp8_rank`, `muse_spark_draft_attention_front/tp8_rank`,
`qwen38_flash_next_layers/w8a8_mxfp4moe_gdn3_qsa1_verify4`, `kimi_k3_kda_layer_front/tp8_rank`.

## Metric definitions

- **Speedup.** Both are reference time / candidate time, with the task's speedup the geometric mean over its test
  cases (AKA `calculate_average_speedup`). All 55 Opus records are `optimize` mode against a FlyDSL baseline.
- **Reward / score.** AKA's score is `max(0, 1 - 1.05 / speedup)` for a correct kernel and 0 otherwise. Our
  reward recomputed with that formula from our speedups gives a mean of 0.0724 on the shared tasks, identical to
  our logged reward mean (0.0724), so the two use the same scoring.
- **Samples.** Opus has 1 attempt per task with a 2-hour limit and up to 3 iterations. Ours has 4 samples per task
  with a 1-hour clock. Base numbers below are per sample unless marked per task; "best of 4" takes each task's
  fastest correct sample.
- **Correctness gate.** Opus failures include AKA's protected-harness policy (rejecting kernels that add runtime
  patching). Our grader's final grade is the same check family, but we did not verify that policy is identical.
- **Task versions.** Our tasks are AKA 1.0.0 (4a3326724f28) graded as task version 755f8e174dd8, the v1.0.0 tag;
  the leaderboard ran its tasks at AKA a8666be4 (release commit 50bf68d8). We did not diff those task versions.

## Headline (55 shared tasks)

| | Correct | Speedup on correct: mean | geomean | median | Score / reward mean |
|---|---|---|---|---|---|
| Opus 5.5 (1 attempt per task) | 51 / 55 (92.7%) | 1.358 | 1.328 | 1.260 | 0.181 |
| Base, per sample | 210 / 211 graded (99.5%) | 1.131 | 1.124 | 1.114 | 0.072 |
| Base, best of 4 per task | 54 / 54 tasks with a graded sample | | 1.180 | | |

On the 50 tasks both solve, Opus's geomean speedup is 1.307 against the base's 1.123 (per-task geomean over
samples) or 1.184 (best of 4). Base is faster on 1 of 50 tasks per sample, 7 of 50 best of 4.

Base is more often correct; Opus is much faster when correct. All 4 Opus misses are tasks the base solves.

## Per op family

| Category | Tasks | Opus correct | Base correct samples | Opus geomean | Base geomean | Base faster (both correct) |
|---|---|---|---|---|---|---|
| activation | 1 | 1/1 | 4/4 | 1.193 | 1.085 | 0/1 |
| attention | 9 | 9/9 | 34/34 | 1.325 | 1.111 | 0/9 |
| convolution | 1 | 1/1 | 4/4 | 1.855 | 1.161 | 0/1 |
| gemm | 27 | 23/27 | 105/105 | 1.320 | 1.155 | 0/23 |
| kv_cache | 1 | 1/1 | 0/0 (ungradable) | 2.906 | n/a | 0/0 |
| moe | 3 | 3/3 | 12/12 | 1.550 | 1.126 | 0/3 |
| normalization | 8 | 8/8 | 31/32 | 1.105 | 1.043 | 1/8 |
| positional | 2 | 2/2 | 8/8 | 1.251 | 1.111 | 0/2 |
| state_space | 3 | 3/3 | 12/12 | 1.451 | 1.125 | 0/3 |

Opus leads every family on speed. Normalization is closest (1.105 vs 1.043).

## Task-level differences

Base correct, Opus not (all GEMM):

| Task | Base | Opus failure |
|---|---|---|
| `gemm_a16w16/n2048_k2048` | 4/4, 1.063 | task validation: initial candidate failed case `m48` |
| `gemm_a16w16/n32_k6144` | 4/4, 1.135 | harness policy: runtime patching in `skinny_gemm.py` |
| `gemm_a16w16/n3584_k512` | 1/1 graded, 1.114 | harness policy: runtime patching in `pgemm.py` |
| `gemm_a16w16/n7168_k512` | 4/4, 1.121 | harness policy: runtime patching in `hgemm_v2.py` |

There is no task where Opus is correct and the base has no correct sample.

Base faster than Opus: `normalization/softmax/f32_n2048`, 1.060 vs 1.043.

Opus at least 1.5x the base's speedup:

| Task | Opus | Base |
|---|---|---|
| `state_space/gdn_chunk_fwd_h/bf16_hk16_h32_k128_v128_c64` | 2.089 | 1.222 |
| `convolution/conv3d/bf16_cin384_cout384_k3` | 1.855 | 1.161 |
| `attention/paged_attention_decode/fp8kv_pertensor_q8_kv1_d128_p1024` | 1.663 | 1.049 |

## The 4 tasks our grader could not grade

| Task | Opus | Base graded samples |
|---|---|---|
| `flash_attention_fwd/fp8_causal_gqa_h64_kv8_d128` | correct, 1.048 (score 0, under the 1.05 threshold), agent 3,513 s | 2 of 4, both correct |
| `gemm_a16w16/n3584_k512` | rejected by harness policy, agent 4,984 s | 1 of 4, correct |
| `fused_rope_reshape_cache/bf16_q32_kv8_d128_p16` | correct, 2.906 (score 0.639), agent 2,222 s | 0 of 4 |
| `qwen38_flash_next_layers/w8a8_mxfp4moe_gdn3_qsa1_verify4` | not in the leaderboard | 0 of 4 |

So the leaderboard graded the first three, which argues that our failures are on our grader's side (the
1,200 s client timeout) rather than in the tasks.
