"""Write a synthetic GRPO batch shaped like job 656867's for --load-debug-rollout-data (train-only benchmark).

656867 per step: 512 samples (32 prompts x 16), mean total length 29.6-30.4k tokens (prompt ~7.6k + multi-turn
response ~22.7k), mean loss-masked (assistant) tokens ~5.1-6.1k, longest ~64k, about 15.5M tokens and ~250
microbatches at 8192 tokens per GPU x CP8. Token ids are windows of real SWE prompt text, so a trained router sees
natural text. Rewards are Bernoulli(0.37) per sample, so most groups have a nonzero advantage.

usage: python3 make_batch.py --out DIR [--num-steps 3] [--n-samples 512] [--seed 0]
writes DIR/rollout_<id>.pt for id in [0, num_steps) and DIR/lengths.json.
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from miles.utils.types import Sample


def token_pool(tokenizer, data_path: str, target_tokens: int) -> np.ndarray:
    ids: list[int] = []
    with open(data_path) as f:
        for line in f:
            ids.extend(tokenizer(json.loads(line)["prompt"], add_special_tokens=False)["input_ids"])
            if len(ids) >= target_tokens:
                break
    return np.asarray(ids, dtype=np.int64)


def sample_lengths(rng: np.random.Generator, n_groups: int, n_per_group: int, args) -> list[tuple[int, int, int]]:
    """(prompt, response, assistant tokens) per sample."""
    out = []
    for _ in range(n_groups):
        prompt = int(np.clip(rng.normal(args.mean_prompt, args.mean_prompt * 0.2), 2000, 20000))
        for _ in range(n_per_group):
            # lognormal with the requested mean
            sigma = args.sigma
            mu = np.log(args.mean_response) - sigma**2 / 2
            resp = int(np.clip(rng.lognormal(mu, sigma), 2000, args.max_total - prompt))
            assistant = int(np.clip(resp * args.assistant_frac * rng.uniform(0.7, 1.3), 200, resp))
            out.append((prompt, resp, assistant))
    return out


def loss_mask_for(rng: np.random.Generator, resp: int, assistant: int) -> list[int]:
    """Alternate assistant turns (1) and tool output (0), ~30 turns, assistant tokens summing to ``assistant``."""
    turns = max(1, min(30, assistant // 150))
    a_cuts = np.sort(rng.choice(np.arange(1, assistant), size=turns - 1, replace=False)) if turns > 1 else []
    a_lens = np.diff(np.concatenate([[0], a_cuts, [assistant]])).astype(int)
    tool = resp - assistant
    t_cuts = np.sort(rng.choice(np.arange(1, max(tool, 2)), size=turns - 1, replace=False)) if turns > 1 and tool > turns else []
    t_lens = np.diff(np.concatenate([[0], t_cuts, [tool]])).astype(int) if len(t_cuts) else [tool] + [0] * (turns - 1)
    mask: list[int] = []
    for a, t in zip(a_lens, t_lens):
        mask += [1] * int(a) + [0] * int(t)
    return mask[:resp] + [0] * (resp - len(mask))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--hf-checkpoint", default="/shared_inference/models/Qwen/Qwen3.5-397B-A17B")
    p.add_argument("--data", default="/shared_inference/yuankach/mlperf-rl/data/swe/r2e_easy_train_miles.jsonl")
    p.add_argument("--num-steps", type=int, default=3)
    p.add_argument("--n-samples", type=int, default=512)
    p.add_argument("--n-per-prompt", type=int, default=16)
    p.add_argument("--mean-prompt", type=float, default=7640)
    p.add_argument("--mean-response", type=float, default=22700)
    p.add_argument("--sigma", type=float, default=0.45)
    p.add_argument("--assistant-frac", type=float, default=0.25)
    p.add_argument("--max-total", type=int, default=65536)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.hf_checkpoint, trust_remote_code=True)
    pool = token_pool(tok, args.data, 3_000_000)
    print(f"token pool {len(pool)}")

    summary = []
    for step in range(args.num_steps):
        rng = np.random.default_rng(args.seed + step)
        random.seed(args.seed + step)
        lens = sample_lengths(rng, args.n_samples // args.n_per_prompt, args.n_per_prompt, args)
        samples = []
        for i, (prompt, resp, assistant) in enumerate(lens):
            total = prompt + resp
            start = int(rng.integers(0, len(pool) - total)) if len(pool) > total else 0
            tokens = np.resize(pool[start:], total).tolist()
            s = Sample(
                group_index=i // args.n_per_prompt,
                index=i,
                prompt="synthetic",
                tokens=tokens,
                response_length=resp,
                reward=float(rng.random() < 0.37),
                loss_mask=loss_mask_for(rng, resp, assistant),
                rollout_log_probs=(-np.abs(rng.normal(0.17, 0.3, resp))).astype(np.float32).tolist(),
                status=Sample.Status.COMPLETED,
            )
            samples.append(s.to_dict())
        torch.save(dict(rollout_id=step, metadata={}, samples=samples), out / f"rollout_{step}.pt")
        tot = [p_ + r for p_, r, _ in lens]
        summary.append(
            dict(
                step=step,
                n=len(lens),
                tokens=int(sum(tot)),
                mean_total=float(np.mean(tot)),
                max_total=int(max(tot)),
                mean_response=float(np.mean([r for _, r, _ in lens])),
                mean_assistant=float(np.mean([a for _, _, a in lens])),
            )
        )
        print(summary[-1], flush=True)
    (out / "lengths.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
