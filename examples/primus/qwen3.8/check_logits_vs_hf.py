"""Compare Megatron (Miles' Qwen3.5 spec, optionally through --primus-config) logits with HF transformers.

Runs on one GPU (TP=PP=CP=1). The Megatron model is built the way the trainer builds it and loaded
from --load (a torch_dist checkpoint) or, without --load, from --hf-checkpoint through mbridge. A few
prompts are packed into one THD batch, so sequence boundaries in the GDN and attention kernels are
exercised. The HF model then scores each prompt on its own. Reported per prompt and overall: max and
mean |logprob| difference at the next tokens, KL(HF || Megatron) over the vocabulary, top-1
agreement and the next-token cross-entropy of both.

usage (in the container, from the Miles checkout):
  MODEL_ARGS=$(python miles/utils/external_utils/model_args_utils.py qwen3.8-27B)
  PYTHONPATH=/root/Megatron-LM:$PWD torchrun --nproc-per-node 1 examples/primus/qwen3.8/check_logits_vs_hf.py \
    $MODEL_ARGS --hf-checkpoint <hf dir> [--load <torch_dist dir>] \
    [--primus-config examples/primus/qwen3.8-27B-bf16-rl.yaml --primus-path <Primus>] --out result.json
"""

import gc
import json
import os

import torch
import torch.distributed as dist
import torch.nn.functional as F
from megatron.core.enums import ModelType
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.training.arguments import parse_args, validate_args
from megatron.training.checkpointing import load_checkpoint
from megatron.training.training import get_model

import miles_plugins.mbridge  # noqa: F401
from mbridge import AutoBridge
from miles.backends.megatron_utils.arguments import set_default_megatron_args
from miles.backends.megatron_utils.fp32_param_utils import enforce_marked_param_dtypes
from miles.backends.megatron_utils.initialize import init
from miles.backends.megatron_utils.model_provider import get_model_provider_func
from miles.backends.primus_utils.config_bridge import PrimusConfigBridge, add_primus_arguments
from miles.utils.logging_utils import configure_logger_raw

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


def add_check_args(parser):
    add_primus_arguments(parser)
    parser.add_argument("--hf-checkpoint", type=str, required=True)
    parser.add_argument("--megatron-to-hf-mode", choices=["raw", "bridge"], default="raw")
    parser.add_argument("--custom-model-provider-path", type=str, default=None)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument(
        "--save-token-logprobs", type=str, default=None, help="torch.save the per-prompt next-token logprobs here"
    )
    parser.add_argument("--repeat-prompts", type=int, default=1, help="repeat each prompt to lengthen it")
    try:
        parser.add_argument("--padded-vocab-size", type=int, default=None)
    except Exception:
        pass
    return parser


def get_args():
    bridge = PrimusConfigBridge.from_argv()
    provider = add_check_args if bridge is None else bridge.wrap_extra_args_provider(add_check_args)
    args = parse_args(provider)
    args = set_default_megatron_args(args)
    args.debug_deterministic_collective = False
    args.enable_witness = False
    args.micro_batch_size = 1
    args.global_batch_size = 1
    if args.load:
        args.finetune = True
        args.no_load_optim = True
        args.no_load_rng = True
    validate_args(args)
    if bridge is not None:
        args = bridge.attach(args)
    return args, bridge is not None


def megatron_logits(args, token_lists):
    model = get_model(get_model_provider_func(args), ModelType.encoder_or_decoder, wrap_with_ddp=False)
    enforce_marked_param_dtypes(model)
    if args.load:
        load_checkpoint(model, None, None, checkpointing_context={}, skip_load_to_model_and_opt=False)
        source = f"torch_dist {args.load}"
    else:
        AutoBridge.from_pretrained(args.hf_checkpoint, trust_remote_code=True).load_weights(
            model, args.hf_checkpoint, memory_efficient=True
        )
        source = f"mbridge HF {args.hf_checkpoint}"
    m = model[0]
    m.eval()

    lens = [len(t) for t in token_lists]
    cu = torch.tensor([0] + list(torch.tensor(lens).cumsum(0)), dtype=torch.int32, device="cuda")
    tokens = torch.tensor([t for ts in token_lists for t in ts], dtype=torch.long, device="cuda").unsqueeze(0)
    position_ids = torch.cat([torch.arange(n, device="cuda") for n in lens]).unsqueeze(0)
    psp = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=cu,
        cu_seqlens_kv=cu,
        max_seqlen_q=max(lens),
        max_seqlen_kv=max(lens),
    )
    with torch.no_grad():
        out = m(input_ids=tokens, position_ids=position_ids, attention_mask=None, packed_seq_params=psp)
    out = out.float().squeeze(0)  # [T, padded_vocab]
    per_seq = [out[cu[i] : cu[i + 1]].cpu() for i in range(len(lens))]
    del model, m, out
    gc.collect()
    torch.cuda.empty_cache()
    return per_seq, source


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


def compare(meg, hf, ts):
    vocab = hf.shape[-1]
    meg = meg[:, :vocab]
    lp_m = F.log_softmax(meg, -1)
    lp_h = F.log_softmax(hf, -1)
    nxt = torch.tensor(ts[1:])
    tok_m = lp_m[:-1].gather(-1, nxt[:, None]).squeeze(-1)
    tok_h = lp_h[:-1].gather(-1, nxt[:, None]).squeeze(-1)
    d = (tok_m - tok_h).abs()
    kl = (lp_h.exp() * (lp_h - lp_m)).sum(-1)
    token_logprobs = {"tokens": ts, "hf": tok_h, "megatron": tok_m}
    return token_logprobs, {
        "tokens": len(ts),
        "logprob_abs_diff_max": d.max().item(),
        "logprob_abs_diff_mean": d.mean().item(),
        "kl_hf_meg_mean": kl.mean().item(),
        "kl_hf_meg_max": kl.max().item(),
        "top1_agree": (meg.argmax(-1) == hf.argmax(-1)).float().mean().item(),
        "ce_megatron": (-tok_m).mean().item(),
        "ce_hf": (-tok_h).mean().item(),
        "logits_abs_diff_max": (meg - hf).abs().max().item(),
    }


def main():
    configure_logger_raw()
    local_rank = int(os.getenv("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    for k, v in (("WORLD_SIZE", "1"), ("RANK", "0"), ("LOCAL_RANK", "0")):
        os.environ.setdefault(k, v)
    os.environ.setdefault("MASTER_ADDR", "localhost")
    os.environ.setdefault("MASTER_PORT", "12356")
    dist.init_process_group(backend="nccl", world_size=1, rank=0, device_id=torch.device(f"cuda:{local_rank}"))
    args, via_primus = get_args()
    init(args)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.hf_checkpoint, trust_remote_code=True)
    token_lists = [tok.encode(" ".join([p] * args.repeat_prompts), add_special_tokens=False) for p in PROMPTS]

    meg, source = megatron_logits(args, token_lists)
    hf, hf_class = hf_logits(args.hf_checkpoint, token_lists)

    compared = [compare(m, h, ts) for m, h, ts in zip(meg, hf, token_lists, strict=True)]
    per_prompt = [r for _, r in compared]
    if args.save_token_logprobs:
        torch.save([t for t, _ in compared], args.save_token_logprobs)
    n = sum(r["tokens"] - 1 for r in per_prompt)
    overall = {
        "logprob_abs_diff_max": max(r["logprob_abs_diff_max"] for r in per_prompt),
        "logprob_abs_diff_mean": sum(r["logprob_abs_diff_mean"] * (r["tokens"] - 1) for r in per_prompt) / n,
        "kl_hf_meg_mean": sum(r["kl_hf_meg_mean"] * r["tokens"] for r in per_prompt)
        / sum(r["tokens"] for r in per_prompt),
        "top1_agree": sum(r["top1_agree"] * r["tokens"] for r in per_prompt) / sum(r["tokens"] for r in per_prompt),
        "ce_megatron": sum(r["ce_megatron"] * (r["tokens"] - 1) for r in per_prompt) / n,
        "ce_hf": sum(r["ce_hf"] * (r["tokens"] - 1) for r in per_prompt) / n,
    }
    result = {
        "megatron_source": source,
        "via_primus_config": via_primus,
        "hf_class": hf_class,
        "packed_thd_prompts": len(token_lists),
        "overall": overall,
        "per_prompt": per_prompt,
    }
    print(json.dumps(result, indent=2))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
