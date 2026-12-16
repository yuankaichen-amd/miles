#!/bin/bash
# Low-memory HF download (login-node safe): list files via the API, fetch with wget -c.
# usage: dl_hf.sh <repo> <model|dataset> <dest>
set -euo pipefail
repo=$1; kind=$2; dest=$3
api=https://huggingface.co/api/${kind}s/${repo}; [ $kind = model ] && api=https://huggingface.co/api/models/${repo}
pre=https://huggingface.co; [ $kind = dataset ] && pre=https://huggingface.co/datasets
mkdir -p $dest
curl -s $api | python3 -c "import json,sys;[print(s['rfilename']) for s in json.load(sys.stdin)['siblings']]" | while read f; do
  mkdir -p "$dest/$(dirname $f)"; echo "$f"
done | xargs -P 4 -I{} wget -q -c -O "$dest/{}" "$pre/$repo/resolve/main/{}"
echo "done $repo"
