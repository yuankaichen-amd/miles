#!/usr/bin/env python3
"""Check, in a run with MXFP8_EXPERTS=1, that each engine holds the trainer's experts in MXFP8 after a real weight sync.

watch <ws_debug dir> <out dir> <layers> <versions>
    Needs only HTTP access to the engines, whose URLs it reads from the run's WS_DEBUG=1 records. At each new weight
    version it saves the SHA-256 of the layers' expert tensors on every engine GPU (out/v<version>.json) and stops after
    <versions> of them.
compare <expert-dump dir> <sync> <v*.json>
    Inside the run's image, CPU or GPU. Quantizes the BF16 experts that the trainer saved (EXPERT_DUMP_SYNCS) with
    SGLang's reference quantizer and aiter's own layout functions, neither of which a sync uses, and compares.
"""

import glob
import hashlib
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TENSORS = ("w13_weight", "w13_weight_scale_inv", "w2_weight", "w2_weight_scale_inv")
TP, GROUP = 8, 32


def http(url, body=None, timeout=300):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as r:
        return json.loads(r.read())


def version(url):
    return str(http(f"{url}/model_info", timeout=60).get("weight_version"))


def rank_checksums(x):
    """{tp rank: {tensor: sha256}} from the nested /weights_checker reply."""
    if isinstance(x, dict) and "checksums" in x:
        info = x["parallelism_info"]
        return {(info[0] if isinstance(info, list) else info)["tp_rank"]: x["checksums"]}
    parts = x.values() if isinstance(x, dict) else x if isinstance(x, list) else ()
    return {k: v for part in parts for k, v in rank_checksums(part).items()}


def snapshot(url, names):
    while True:
        before = version(url)
        reply = http(f"{url}/weights_checker", {"action": "raw_checksum", "names": names})
        assert reply["success"], reply
        if version(url) == before:
            return before, rank_checksums(reply["ranks"])


def watch(debug_dir, out, layers, count):
    names = [f"model.layers.{layer}.mlp.experts.{t}" for layer in layers.split(",") for t in TENSORS]
    Path(out).mkdir(parents=True, exist_ok=True)
    seen, urls = set(), set()
    while len(seen) < int(count):
        time.sleep(5)
        if not urls:
            for f in glob.glob(f"{debug_dir}/client.*.jsonl"):
                with open(f) as lines:
                    urls |= {json.loads(line)["url"] for _, line in zip(range(200), lines) if '"url"' in line}
            continue
        try:
            versions = {version(u) for u in urls}
            if len(versions) != 1 or versions <= seen | {"None", "default"}:
                continue
            with ThreadPoolExecutor(len(urls)) as pool:
                got = dict(zip(sorted(urls), pool.map(lambda u: snapshot(u, names), sorted(urls)), strict=True))
        except OSError as e:
            print("engine not reachable, trying again:", e, flush=True)
            continue
        if {v for v, _ in got.values()} != versions:
            continue
        v = versions.pop()
        seen.add(v)
        path = Path(out) / f"v{v}.json"
        path.write_text(json.dumps({u: ranks for u, (_, ranks) in got.items()}))
        print(time.strftime("%FT%TZ", time.gmtime()), f"weight version {v}: {len(got)} engines -> {path}", flush=True)


def compare(dump_dir, sync, *snapshots):
    import torch
    from aiter.ops.shuffle import shuffle_scale, shuffle_scale_a16w4, shuffle_weight_a16w4
    from sglang.srt.layers.quantization.fp8_utils import _mxfp8_group_quantize_torch

    def sha(t):
        return hashlib.sha256(t.detach().cpu().contiguous().flatten().view(torch.uint8).numpy()).hexdigest()

    def quantize(x):
        q, s = _mxfp8_group_quantize_torch(x.reshape(-1, x.shape[-1]).contiguous())
        return q.view_as(x).contiguous(), s.contiguous()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    files = sorted(glob.glob(f"{dump_dir}/sync{sync}-*.pt"))
    experts = {}
    for f in files:
        for name, w in torch.load(f, mmap=True).items():
            layer = int(name.split(".layers.")[1].split(".")[0])
            kind, expert = name.split(".experts.")[1].split(".weight")
            experts.setdefault((layer, kind), {})[int(expert)] = w
    engines = {s: json.load(open(s)) for s in snapshots}
    same = {s: dict.fromkeys(e, 0) for s, e in engines.items()}
    total = 0
    layers = sorted({layer for layer, _ in experts})
    for layer in layers:
        fc1, fc2 = (experts[layer, k] for k in ("linear_fc1", "linear_fc2"))
        assert sorted(fc1) == sorted(fc2) == list(range(len(fc1))), f"layer {layer}: incomplete dump"
        gate_up = torch.stack([fc1[e] for e in range(len(fc1))]).to(device)
        down = torch.stack([fc2[e] for e in range(len(fc2))]).to(device)
        assert gate_up.dtype == down.dtype == torch.bfloat16
        inter = gate_up.shape[1] // 2
        size = inter // TP
        for rank in range(TP):
            a, b = size * rank, size * (rank + 1)
            q13, s13 = quantize(torch.cat([gate_up[:, a:b], gate_up[:, inter + a : inter + b]], 1))
            q2, s2 = quantize(down[:, :, a:b])
            want = {
                "w13_weight": shuffle_weight_a16w4(q13, 16, True),
                "w13_weight_scale_inv": shuffle_scale_a16w4(s13, len(fc1), True),
                "w2_weight": shuffle_weight_a16w4(q2, 16, False),
                "w2_weight_scale_inv": shuffle_scale(s2),
            }
            for tensor, value in want.items():
                total += 1
                digest = sha(value)
                for s, engine in engines.items():
                    for url, ranks in engine.items():
                        same[s][url] += ranks[str(rank)][f"model.layers.{layer}.mlp.experts.{tensor}"] == digest
    print(f"trainer experts saved at sync {sync}: layers {layers}, {len(files)} files, {len(fc1)} experts per layer")
    for s, per_engine in same.items():
        for url, n in per_engine.items():
            print(f"{Path(s).name} {url}: {n} of {total} expert tensors equal the MXFP8 form of those weights")


if __name__ == "__main__":
    {"watch": watch, "compare": compare}[sys.argv[1]](*sys.argv[2:])
