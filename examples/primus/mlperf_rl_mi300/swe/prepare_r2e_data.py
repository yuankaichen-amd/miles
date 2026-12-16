"""Convert the MLPerf ``benchmark_r2e_gym_easy_{train,val}.jsonl`` (NeMo Gym format) to Miles prompt data.

The agent function forwards ``metadata.responses_create_params`` to ``swe_agents /run`` unchanged; ``prompt`` is only
a placeholder (OpenHands renders its own prompts from the instance).
"""

import argparse
import json

parser = argparse.ArgumentParser()
parser.add_argument("input")
parser.add_argument("output")
parser.add_argument("--limit", type=int)
parser.add_argument("--instance-ids", help="comma-separated instance ids to keep")
args = parser.parse_args()

keep = set(args.instance_ids.split(",")) if args.instance_ids else None
n = 0
with open(args.input) as fin, open(args.output, "w") as fout:
    for line in fin:
        row = json.loads(line)
        rcp = row["responses_create_params"]
        meta = rcp["metadata"]
        if keep and meta["instance_id"] not in keep:
            continue
        fout.write(json.dumps({"prompt": meta["problem_statement"], "metadata": {"responses_create_params": rcp}}) + "\n")
        n += 1
        if args.limit and n >= args.limit:
            break
print(f"wrote {n} rows to {args.output}")
