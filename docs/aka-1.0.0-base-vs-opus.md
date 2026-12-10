# AKA 1.0.0 FlyDSL: GLM-5.3-Flash base vs Claude Opus 5.5

Compares our base-model eval ([aka-1.0.0-base-eval-results.md](aka-1.0.0-base-eval-results.md), all 248
episodes graded, including the 13 re-graded from saved kernels) with the AgentKernelArena v0 leaderboard entry `claude_code__claude-opus-5-5__high__flydsl__651ca7abf0df`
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
  reward recomputed with that formula from our speedups gives a mean of 0.0818 on the shared tasks, identical to
  our logged reward mean (0.0818), so the two use the same scoring.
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
| Base, per sample | 219 / 220 (99.5%) | 1.159 | 1.142 | 1.115 | 0.082 |
| Base, best of 4 per task | 55 / 55 tasks | | 1.201 | | |

On the 51 tasks both solve, Opus's geomean speedup is 1.328 against the base's 1.143 (per-task geomean over
samples) or 1.205 (best of 4). Base is faster on 1 of 51 tasks per sample, 7 of 51 best of 4.

Before the re-grade (211 of 220 shared-task samples graded, fused_rope with none), the base was 210 / 211 correct,
geomean 1.124, reward 0.072, and 1.184 best of 4 on 50 tasks both solved. The re-grade added fused_rope as a
51st both-solved task, where the base is close to Opus (2.763 per sample, 2.855 best of 4, vs 2.906).

Base is more often correct; Opus is much faster when correct. All 4 Opus misses are tasks the base solves.

## Per op family

| Category | Tasks | Opus correct | Base correct samples | Opus geomean | Base geomean | Base faster (both correct) |
|---|---|---|---|---|---|---|
| activation | 1 | 1/1 | 4/4 | 1.193 | 1.085 | 0/1 |
| attention | 9 | 9/9 | 36/36 | 1.325 | 1.104 | 0/9 |
| convolution | 1 | 1/1 | 4/4 | 1.855 | 1.161 | 0/1 |
| gemm | 27 | 23/27 | 108/108 | 1.320 | 1.154 | 0/23 |
| kv_cache | 1 | 1/1 | 4/4 | 2.906 | 2.763 | 0/1 |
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
| `gemm_a16w16/n3584_k512` | 4/4, 1.134 | harness policy: runtime patching in `pgemm.py` |
| `gemm_a16w16/n7168_k512` | 4/4, 1.121 | harness policy: runtime patching in `hgemm_v2.py` |

There is no task where Opus is correct and the base has no correct sample.

Base faster than Opus: `normalization/softmax/f32_n2048`, 1.060 vs 1.043.

Opus at least 1.5x the base's speedup:

| Task | Opus | Base |
|---|---|---|
| `state_space/gdn_chunk_fwd_h/bf16_hk16_h32_k128_v128_c64` | 2.089 | 1.222 |
| `convolution/conv3d/bf16_cin384_cout384_k3` | 1.855 | 1.161 |
| `attention/paged_attention_decode/fp8kv_pertensor_q8_kv1_d128_p1024` | 1.663 | 1.049 |

## The 4 tasks that needed a re-grade

During the eval these 4 tasks never received a final grade. Re-grading the 13 missing samples from their
saved kernels, with a 120-minute grade deadline, graded all of them as correct (grade times 25-119 min).

| Task | Opus | Base, all 4 samples |
|---|---|---|
| `flash_attention_fwd/fp8_causal_gqa_h64_kv8_d128` | correct, 1.048 (score 0, under the 1.05 threshold), agent 3,513 s | 4/4 correct, 0.996 per sample, 0.997 best (reward 0) |
| `gemm_a16w16/n3584_k512` | rejected by harness policy, agent 4,984 s | 4/4 correct, 1.134 per sample, 1.188 best |
| `fused_rope_reshape_cache/bf16_q32_kv8_d128_p16` | correct, 2.906 (score 0.638), agent 2,222 s | 4/4 correct, 2.763 per sample, 2.855 best |
| `qwen38_flash_next_layers/w8a8_mxfp4moe_gdn3_qsa1_verify4` | not in the leaderboard | 4/4 correct, 1.000-1.003 (reward 0) |

The tasks were fine. The missing grades came from our grader timeouts being shorter than these grades take.
