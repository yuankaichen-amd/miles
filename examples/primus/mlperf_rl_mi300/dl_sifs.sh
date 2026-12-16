#!/bin/bash
# Downloads only the SIFs referenced by the train/val JSONL (951 of 2026), resumable, parallel.
set -euo pipefail
R=/shared_inference/yuankach/mlperf-rl
D=$R/data/benchmark-r2e-gym-easy
OUT=$R/sifs/images
BASE=https://training.mlcommons-storage.org/r2egym-sifs-x86_64
P=${P:-32}
mkdir -p $OUT
python3 -c "
import json
ids=set()
for f in ['$D/benchmark_r2e_gym_easy_train.jsonl','$D/benchmark_r2e_gym_easy_val.jsonl']:
    for l in open(f): ids.add(json.loads(l)['responses_create_params']['metadata']['instance_id'])
print('\n'.join(sorted(ids)))" > $R/data/needed_ids.txt
echo "needed: $(wc -l < $R/data/needed_ids.txt)"
awk 'NR==FNR{need["images/"$1".sif"]=1;next} ($2 in need)' $R/data/needed_ids.txt $R/data/r2egym-sifs-x86_64.md5 > $R/data/needed.md5
echo "in bundle: $(wc -l < $R/data/needed.md5)"
awk '{print $2}' $R/data/needed.md5 | xargs -P $P -I{} bash -c 'f={}; [ -f "'$OUT'/$(basename $f).ok" ] && exit 0; wget -q -c -O "'$OUT'/$(basename $f)" "'$BASE'/$f" && touch "'$OUT'/$(basename $f).ok" || echo "FAIL $f"'
cd $R/sifs && md5sum -c --quiet $R/data/needed.md5 && echo "ALL MD5 OK"
