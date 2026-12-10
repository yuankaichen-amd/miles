"""HF transformers reference logits for check_logits_vs_hf.py, in a process of its own.

Models newer than the container's transformers (Qwen4: transformers main plus tiktoken) can then be
scored from a side install on PYTHONPATH without touching the Megatron/Miles environment. Tokenizes
PROMPTS with the checkpoint's tokenizer, scores each prompt on its own and saves
{"token_lists", "logits", "hf_class"} for check_logits_vs_hf.py --hf-logits.

usage: python hf_reference_logits.py --hf-checkpoint <hf dir> --out hf_logits.pt [--repeat-prompts N]
"""

import argparse
import gc

import torch

PROMPTS = [
    "The quick brown fox jumps over the lazy dog. In computer science, a linked list is a linear collection of "
    "data elements whose order is not given by their physical placement in memory. Instead, each element points "
    "to the next.",
    "<|im_start|>user\nWrite a HIP kernel that adds two float vectors of length n.<|im_end|>\n<|im_start|>assistant\n"
    "<think>\nEach thread handles one element: compute the global index from blockIdx and threadIdx, guard "
    "against n, then store a[i] + b[i].\n</think>\n\n```cpp\n__global__ void add(const float* a, const float* b, "
    "float* c, int n) {\n  int i = blockIdx.x * blockDim.x + threadIdx.x;\n  if (i < n) c[i] = a[i] + b[i];\n}\n```",
    "Let x satisfy 3x + 7 = 22. Subtracting 7 from both sides gives 3x = 15, so x = 5. Therefore the answer is "
    "\\boxed{5}. Now consider the sequence 1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987.",
]


def tokenize(hf_dir, repeat_prompts):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(hf_dir, trust_remote_code=True)
    return [tok.encode(" ".join([p] * repeat_prompts), add_special_tokens=False) for p in PROMPTS]


def hf_logits(hf_dir, token_lists):
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(hf_dir, trust_remote_code=True)
    text_config = getattr(config, "text_config", config)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            hf_dir, config=text_config, dtype=torch.bfloat16, trust_remote_code=True
        )
    except Exception:
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(hf_dir, dtype=torch.bfloat16, trust_remote_code=True)
    model = model.cuda().eval()
    outs = []
    with torch.no_grad():
        for ts in token_lists:
            ids = torch.tensor(ts, device="cuda").unsqueeze(0)
            outs.append(model(input_ids=ids).logits.float().squeeze(0).cpu())
    name = type(model).__name__
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return outs, name


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hf-checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--repeat-prompts", type=int, default=1)
    a = p.parse_args()
    import transformers

    token_lists = tokenize(a.hf_checkpoint, a.repeat_prompts)
    logits, name = hf_logits(a.hf_checkpoint, token_lists)
    torch.save({"token_lists": token_lists, "logits": logits, "hf_class": name}, a.out)
    print(f"transformers {transformers.__version__} {name}: {[len(t) for t in token_lists]} tokens -> {a.out}")


if __name__ == "__main__":
    main()
