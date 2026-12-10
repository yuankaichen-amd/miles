"""Make an SGLang-loadable dir from a torch_dist->HF export, which carries only the language-model tensors.

SGLang registers only Qwen3_5ForConditionalGeneration for this config, so it needs the vision tower (and the MTP
head for EAGLE) too. Links the export's shards and writes the tensors missing from it, taken from the original HF
checkpoint, into one extra shard, so every language-model tensor SGLang loads comes from the export.

usage: python assemble_serve_dir.py --export RT --origin HF --out SERVE_DIR
"""

import argparse
import json
import os
import shutil
from collections import defaultdict

from safetensors import safe_open
from safetensors.torch import save_file

p = argparse.ArgumentParser()
p.add_argument("--export", required=True)
p.add_argument("--origin", required=True)
p.add_argument("--out", required=True)
a = p.parse_args()

INDEX = "model.safetensors.index.json"
EXTRA = "model-extra-from-origin.safetensors"
export_map = json.load(open(os.path.join(a.export, INDEX)))["weight_map"]
origin_map = json.load(open(os.path.join(a.origin, INDEX)))["weight_map"]
missing = defaultdict(list)
for key, fname in origin_map.items():
    if key not in export_map:
        missing[fname].append(key)

shutil.rmtree(a.out, ignore_errors=True)
os.makedirs(a.out)
for name in os.listdir(a.export):
    if name != INDEX:
        os.symlink(os.path.realpath(os.path.join(a.export, name)), os.path.join(a.out, name))

extra = {}
for fname, keys in missing.items():
    with safe_open(os.path.join(a.origin, fname), framework="pt") as f:
        for key in keys:
            extra[key] = f.get_tensor(key)
weight_map = dict(export_map)
if extra:
    save_file(extra, os.path.join(a.out, EXTRA), metadata={"format": "pt"})
    weight_map.update({key: EXTRA for key in extra})
json.dump({"metadata": {}, "weight_map": weight_map}, open(os.path.join(a.out, INDEX), "w"), indent=2)
print(f"{len(export_map)} tensors from {a.export}, {len(extra)} from {a.origin} -> {a.out}")
