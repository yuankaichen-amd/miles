"""Greedy decode of the same DAPO prompts through one SGLang engine, for the CUDA-graph A/B.

python3 graph_check.py --out DIR --name NAME --tp 2 --base-gpu 0 --port 31000 [--graph] [--routed-experts]
python3 graph_check.py --compare DIR

The engine is built like Miles' rollout engines (triton attention, AITER MoE, the same context length), so a
capture failure in GDN, QSA or the hyper-connections shows up at engine start, and divergence from the eager
engine shows up in the greedy tokens. Writes NAME.json with the output ids and decode timing.
"""

import argparse
import glob
import json
import os
import time


def _prompts(hf_ckpt: str, data: str, n: int) -> list[list[int]]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(hf_ckpt, trust_remote_code=True)
    rows = []
    with open(data) as f:
        for line in f:
            rows.append(json.loads(line)["prompt"])
            if len(rows) == n:
                break
    return [tok.apply_chat_template(r, tokenize=True, add_generation_prompt=True) for r in rows]


def _engine_kwargs(args) -> dict:
    from sglang.srt.server_args import ServerArgs

    # SGLang 1.0's ServerArgs is not a dataclass; its CLI parser lists the accepted names.
    parser = argparse.ArgumentParser(add_help=False)
    ServerArgs.add_cli_args(parser)
    fields = {action.dest for action in parser._actions}
    kw = dict(
        model_path=args.hf_ckpt,
        tp_size=args.tp,
        base_gpu_id=args.base_gpu,
        port=args.port,
        attention_backend="triton",
        mem_fraction_static=0.8,
        context_length=args.context_length,
        trust_remote_code=True,
        log_level="info",
    )
    if "disable_decode_cuda_graph" in fields:
        kw["disable_decode_cuda_graph"] = not args.graph
        kw["disable_prefill_cuda_graph"] = True
    else:
        kw["disable_cuda_graph"] = not args.graph
    if args.graph:
        for name in ("cuda_graph_max_bs_decode", "cuda_graph_max_bs"):
            if name in fields:
                kw[name] = args.max_bs
                break
    if args.routed_experts:
        kw["enable_return_routed_experts"] = True
    if "nccl_port" in fields:
        kw["nccl_port"] = args.port + 100
    return {k: v for k, v in kw.items() if k in fields}


def run(args) -> None:
    import sglang

    prompts = _prompts(args.hf_ckpt, args.data, args.num_prompts)
    result = {"name": args.name, "tp": args.tp, "graph": args.graph, "routed_experts": args.routed_experts}
    t0 = time.perf_counter()
    try:
        engine = sglang.Engine(**_engine_kwargs(args))
    except Exception as e:  # capture failures surface here
        result["error"] = f"{type(e).__name__}: {e}"
        json.dump(result, open(os.path.join(args.out, f"{args.name}.json"), "w"))
        raise
    result["startup_s"] = time.perf_counter() - t0
    sampling = {"temperature": 0.0, "max_new_tokens": args.max_new_tokens, "ignore_eos": True}
    extra = {"return_routed_experts": True} if args.routed_experts else {}
    engine.generate(input_ids=prompts[:1], sampling_params={**sampling, "max_new_tokens": 16})
    for batch in args.batches:
        ids = (prompts * ((batch + len(prompts) - 1) // len(prompts)))[:batch]
        t = time.perf_counter()
        try:
            outs = engine.generate(input_ids=ids, sampling_params=sampling, **extra)
        except TypeError as e:
            result["routed_experts_kwarg_error"] = str(e)
            extra = {}
            t = time.perf_counter()
            outs = engine.generate(input_ids=ids, sampling_params=sampling)
        dt = time.perf_counter() - t
        meta = outs[0].get("meta_info", {})
        result[f"batch{batch}"] = {
            "seconds": dt,
            "per_seq_tok_s": args.max_new_tokens / dt,
            "engine_tok_s": args.max_new_tokens * batch / dt,
            "output_ids": [o.get("output_ids", []) for o in outs[: len(prompts)]],
            "routed_experts_returned": bool(extra and meta.get("routed_experts") is not None),
        }
    engine.shutdown()
    json.dump(result, open(os.path.join(args.out, f"{args.name}.json"), "w"))


def compare(out_dir: str) -> None:
    runs = {}
    for p in sorted(glob.glob(os.path.join(out_dir, "*.json"))):
        r = json.load(open(p))
        runs[r["name"]] = r
    base = runs.get("eager_tp2")
    for name, r in runs.items():
        if "error" in r:
            print(f"{name}: FAILED {r['error'][:300]}")
            continue
        line = [f"{name}: startup {r['startup_s']:.0f}s"]
        for k in sorted((k for k in r if k.startswith("batch")), key=lambda k: int(k[5:])):
            b = r[k]
            line.append(f"{k} per-seq {b['per_seq_tok_s']:.1f} tok/s engine {b['engine_tok_s']:.0f} tok/s")
        print("; ".join(line))
        if base is not None and name != "eager_tp2" and "error" not in base:
            k = min((k for k in r if k.startswith("batch")), key=lambda k: int(k[5:]))
            prefixes = []
            for a, b in zip(base[k]["output_ids"], r[k]["output_ids"]):
                n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
                prefixes.append(n)
            print(f"  greedy tokens identical to eager_tp2 for the first {prefixes} tokens (of {len(base[k]['output_ids'][0])})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out")
    p.add_argument("--name")
    p.add_argument("--tp", type=int, default=2)
    p.add_argument("--base-gpu", type=int, default=0)
    p.add_argument("--port", type=int, default=31000)
    p.add_argument("--graph", action="store_true")
    p.add_argument("--routed-experts", action="store_true")
    p.add_argument("--max-bs", type=int, default=64)
    p.add_argument("--batches", type=int, nargs="+", default=[8, 32])
    p.add_argument("--num-prompts", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--context-length", type=int, default=33792)
    p.add_argument("--hf-ckpt", default=os.environ.get("HF_CKPT"))
    p.add_argument("--data", default="/shared_nfs/yuankach/datasets/dapo-math-17k/dapo-math-17k.jsonl")
    p.add_argument("--compare")
    a = p.parse_args()
    if a.compare:
        compare(a.compare)
    else:
        os.makedirs(a.out, exist_ok=True)
        run(a)
