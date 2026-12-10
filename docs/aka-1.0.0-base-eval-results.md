# AKA 1.0.0 base eval: final results

Eval of the GLM-5.3-Flash base model on the AKA 1.0.0 FlyDSL task set (62 tasks × 4 samples = 248
episodes), run with `run_glm53_hip_cc_reeval.sbatch` and resumed by `rl-main/watch-resume-evals.sh`.
Episodes are in `/shared_inference/yuankach/glm53/hip-cc/phase0/aka-1.0.0-eval/base/{a,b}/episodes.jsonl`.

The rollout chain was stopped on 2026-12-09 at 235 of 248 graded. The remaining 13 episodes, from 4 tasks,
had rolled out but never received a final grade. On 2026-12-10 their saved final kernels were re-graded
with longer grade timeouts (see below), so all 248 episodes are now graded.

## Results

| | Episodes graded | Correct | Mean reward |
|---|---|---|---|
| Runner a | 124 / 124 | 123 | 0.0598 |
| Runner b | 124 / 124 | 121 | 0.0925 |
| **Total** | **248 / 248** | **244 (98.4%)** | **0.0762** |

Speedup over the reference kernel:

| | n | Mean | Geometric mean | Median |
|---|---|---|---|---|
| Correct episodes | 244 | 1.146 | 1.134 | 1.108 |
| All graded episodes | 248 | 1.128 | | 1.106 |

221 of the 244 correct episodes are faster than the reference. One correct episode has a recorded
speedup of 0 and is left out of the geometric mean.

Before the re-grade (235 graded): 231 correct (98.3%), mean reward 0.0688, mean speedup on correct
episodes 1.122 (geometric mean 1.120).

## The 13 re-graded episodes

The 4 tasks were not broken. Their final grades take 25 minutes to 2 hours on a busy grader, longer
than the old limits allowed (45-minute deadline, 20 minutes per attempt), so every attempt ended as
`final_grade_unavailable`, `runner:no_result` or `driver:ConnectError`.

`examples/hip_cc/scripts/regrade_saved_kernels.py` (branch `cursor/aka100-regrade-8048`) sends each
episode's saved `kernel.bundle`, which is the code its final `/grade` would have used, to the Crusoe
grader at `http://10.245.147.96:18370`. It uses the same `GradeQueue` as the eval, with Crusoe commit
2ee84bad1's timeouts: a 120-minute deadline and 60 minutes per attempt. Results are in
`aka-1.0.0-eval/base/regrade.jsonl`, and the log is `regrade.log` next to it. All 13 kernels come from job 625833.

| Task | Runner | Samples | Speedup | Reward | Grade time |
|---|---|---|---|---|---|
| `flydsl/attention/flash_attention_fwd/fp8_causal_gqa_h64_kv8_d128` | a | 0, 2 | 0.997, 0.996 | 0, 0 | 25-30 min |
| `flydsl/gemm/gemm_a16w16/n3584_k512` | a | 0, 1, 3 | 1.114, 1.119, 1.188 | 0.058, 0.062, 0.116 | 33-87 min |
| `flydsl/kv_cache/fused_rope_reshape_cache/bf16_q32_kv8_d128_p16` | b | 0, 1, 2, 3 | 2.855, 2.684, 2.726, 2.788 | 0.61-0.63 | 39-119 min |
| `flydsl/other/qwen38_flash_next_layers/w8a8_mxfp4moe_gdn3_qsa1_verify4` | b | 0, 1, 2, 3 | 1.000-1.003 | 0 | 66-72 min |

All 13 are correct, with mean reward 0.209. Two grades needed a second attempt after the first hit
the 60-minute attempt cap. The last one finished after 7,139 s, 61 s inside the 120-minute deadline,
so even these limits are tight when the grader is busy.

## Job history

| Job | End | Graded after |
|---|---|---|
| 623599 | time limit | 143 |
| 624097 | preempted | 143 |
| 624191 | time limit | 204 |
| 624887 | finished | 233 |
| 625566 | preempted | 233 |
| 625833 | finished | 235 |
| 626126 | cancelled before start (only the 13 ungraded episodes left) | 235 |
| re-grade of saved kernels (login node, no Slurm job) | finished | 248 |
