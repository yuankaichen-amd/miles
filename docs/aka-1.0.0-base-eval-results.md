# AKA 1.0.0 base eval: final results

Eval of the GLM-5.3-Flash base model on the AKA 1.0.0 FlyDSL task set (62 tasks × 4 samples = 248
episodes), run with `run_glm53_hip_cc_reeval.sbatch` and resumed by `rl-main/watch-resume-evals.sh`.
Episodes are in `/shared_inference/yuankach/glm53/hip-cc/phase0/aka-1.0.0-eval/base/{a,b}/episodes.jsonl`.

Finalized on 2026-12-09 at 235 of 248 graded. The remaining 13 episodes belong to 4 tasks that the
grader never returns a final grade for, so the chain was stopped instead of retried.

## Results

| | Episodes graded | Correct | Mean reward |
|---|---|---|---|
| Runner a | 119 / 124 | 118 | 0.0603 |
| Runner b | 116 / 124 | 113 | 0.0775 |
| **Total** | **235 / 248** | **231 (98.3%)** | **0.0688** |

Speedup over the reference kernel:

| | n | Mean | Geometric mean | Median |
|---|---|---|---|---|
| Correct episodes | 231 | 1.122 | 1.120 | 1.108 |
| All graded episodes | 235 | 1.103 | | 1.106 |

211 of the 231 correct episodes are faster than the reference.

## Ungradable tasks (for the grader owners)

Each of these episodes was rolled out 2–7 times across the resubmits. Every attempt ended without a
final grade, mostly as `final_grade_unavailable`; the rest were `runner:no_result` or
`driver:ConnectError`. Because the same tasks fail every time while other tasks graded normally in
the same jobs, this looks like a grader-side problem with these tasks rather than capacity.

| Task | Missing samples | Attempts per sample |
|---|---|---|
| `flydsl/attention/flash_attention_fwd/fp8_causal_gqa_h64_kv8_d128` | 0, 2 | 6 |
| `flydsl/gemm/gemm_a16w16/n3584_k512` | 0, 1, 3 | 6–7 |
| `flydsl/kv_cache/fused_rope_reshape_cache/bf16_q32_kv8_d128_p16` | 0, 1, 2, 3 | 4–5 |
| `flydsl/other/qwen38_flash_next_layers/w8a8_mxfp4moe_gdn3_qsa1_verify4` | 0, 1, 2, 3 | 2–5 |

The other samples of the first two tasks did grade, so for them the failure is intermittent; for the
last two it is consistent.

## Job history

| Job | End | Graded after |
|---|---|---|
| 623599 | time limit | 143 |
| 624097 | preempted | 143 |
| 624191 | time limit | 204 |
| 624887 | finished | 233 |
| 625566 | preempted | 233 |
| 625833 | finished | 235 |
| 626126 | cancelled before start (only ungradable episodes left) | 235 |
