"""Score check_logits_vs_hf.py's prompts on a running SGLang server and compare its prompt logprobs.

Sends each prompt's token ids to /generate with return_logprob and logprob_start_len 0, then compares
SGLang's input-token logprobs with the HF and Megatron next-token logprobs saved by
check_logits_vs_hf.py --save-token-logprobs. Also runs one greedy chat completion as a sanity check.

usage: python check_sglang_serve.py --url http://127.0.0.1:30000 --token-logprobs lp.pt [--out result.json]
"""

import argparse
import json

import requests
import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", required=True)
    p.add_argument("--token-logprobs", required=True)
    p.add_argument("--out", default=None)
    a = p.parse_args()

    saved = torch.load(a.token_logprobs, weights_only=False)
    rows = []
    for entry in saved:
        r = requests.post(
            f"{a.url}/generate",
            json={
                "input_ids": entry["tokens"],
                "sampling_params": {"max_new_tokens": 1, "temperature": 0},
                "return_logprob": True,
                "logprob_start_len": 0,
            },
            timeout=600,
        )
        r.raise_for_status()
        lps = [x[0] for x in r.json()["meta_info"]["input_token_logprobs"]][1:]
        sg = torch.tensor(lps, dtype=torch.float32)
        row = {"tokens": len(entry["tokens"])}
        for ref in ("hf", "megatron"):
            d = (sg - entry[ref].float()).abs()
            row[f"vs_{ref}_abs_diff_mean"] = d.mean().item()
            row[f"vs_{ref}_abs_diff_max"] = d.max().item()
        rows.append(row)

    chat = requests.post(
        f"{a.url}/v1/chat/completions",
        json={
            "model": "default",
            "messages": [{"role": "user", "content": "What is 17 * 23? Answer with just the number."}],
            "max_tokens": 2048,
            "temperature": 0,
        },
        timeout=600,
    ).json()
    msg = chat["choices"][0]["message"]
    result = {
        "per_prompt": rows,
        "chat_content": msg.get("content"),
        "chat_reasoning_tail": (msg.get("reasoning_content") or "")[-300:],
        "chat_correct": "391" in (msg.get("content") or ""),
    }
    print(json.dumps(result, indent=2))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
