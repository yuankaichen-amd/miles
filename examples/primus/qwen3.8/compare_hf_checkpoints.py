"""Compare two HF safetensors checkpoints tensor by tensor (HF -> torch_dist -> HF round trip check).

Loads one tensor at a time. Every tensor present in both must match in shape, and in value either
exactly or (after casting the exported tensor to the original dtype) bit-exactly; otherwise the
max |difference| is reported. Tensors present on only one side are grouped by name prefix, because
a Megatron export of Qwen3.5 legitimately has no vision tower and, without --mtp-num-layers, no MTP.

usage: python compare_hf_checkpoints.py <original hf dir> <round-trip hf dir> [--out result.json]
"""

import argparse
import json
import os
import re
from collections import Counter

import torch
from safetensors import safe_open


def weight_map(d):
    with open(os.path.join(d, "model.safetensors.index.json")) as f:
        return json.load(f)["weight_map"]


def group(name):
    name = re.sub(r"\.\d+\.", ".N.", name)
    return ".".join(name.split(".")[:3])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("orig")
    p.add_argument("other")
    p.add_argument("--out", default=None)
    a = p.parse_args()

    wo, wn = weight_map(a.orig), weight_map(a.other)
    common = sorted(set(wo) & set(wn))
    only_orig = Counter(group(k) for k in set(wo) - set(wn))
    only_other = Counter(group(k) for k in set(wn) - set(wo))

    handles = {}

    def get(d, wm, k):
        f = os.path.join(d, wm[k])
        if f not in handles:
            handles[f] = safe_open(f, framework="pt", device="cpu")
        return handles[f].get_tensor(k)

    exact, cast_exact, mismatched, shape_bad, dtype_changed = 0, 0, [], [], Counter()
    for k in common:
        x, y = get(a.orig, wo, k), get(a.other, wn, k)
        if x.shape != y.shape:
            shape_bad.append((k, list(x.shape), list(y.shape)))
            continue
        if x.dtype != y.dtype:
            dtype_changed[f"{x.dtype}->{y.dtype}"] += 1
        if x.dtype == y.dtype and torch.equal(x, y):
            exact += 1
        elif torch.equal(x, y.to(x.dtype)):
            cast_exact += 1
        else:
            d = (x.float() - y.float()).abs().max().item()
            mismatched.append((k, d))
    result = {
        "original_tensors": len(wo),
        "roundtrip_tensors": len(wn),
        "common": len(common),
        "exact": exact,
        "exact_after_dtype_cast": cast_exact,
        "dtype_changes": dict(dtype_changed),
        "mismatched": sorted(mismatched, key=lambda t: -t[1])[:50],
        "num_mismatched": len(mismatched),
        "shape_mismatch": shape_bad[:50],
        "only_in_original_by_prefix": dict(only_orig),
        "only_in_roundtrip_by_prefix": dict(only_other),
    }
    result["ok"] = not mismatched and not shape_bad and not only_other
    print(json.dumps(result, indent=2))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
