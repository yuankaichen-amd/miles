"""POST R2E-Gym instances to a Gym swe_agents server's /run and print reward and episode stats.

usage: run_instances.py <task jsonl (NeMo Gym format)> --policy-base-url http://host:port/v1 [--n 2] [--ids a,b]
"""

import argparse
import asyncio
import json
import time

import httpx

parser = argparse.ArgumentParser()
parser.add_argument("data")
parser.add_argument("--gym-url", default="http://127.0.0.1:12000")
parser.add_argument("--policy-base-url", required=True)
parser.add_argument("--model", default="policy")
parser.add_argument("--n", type=int, default=2)
parser.add_argument("--ids")
parser.add_argument("--temperature", type=float, default=1.0)
parser.add_argument("--out")
args = parser.parse_args()

rows = [json.loads(line) for line in open(args.data)]
if args.ids:
    keep = set(args.ids.split(","))
    rows = [r for r in rows if r["responses_create_params"]["metadata"]["instance_id"] in keep]
rows = rows[: args.n]


async def one(client, row):
    rcp = dict(row["responses_create_params"])
    rcp.update(model=args.model, temperature=args.temperature, top_p=1.0)
    iid = rcp["metadata"]["instance_id"]
    t0 = time.time()
    r = await client.post(f"{args.gym_url}/run", json={"responses_create_params": rcp, "policy_base_url": args.policy_base_url})
    dt = time.time() - t0
    if r.status_code != 200:
        print(f"{iid}: HTTP {r.status_code} after {dt:.0f}s: {r.text[:500]}", flush=True)
        return None
    res = r.json()
    n_out = len(res.get("response", {}).get("output", []))
    keys = ("reward", "resolved", "mask_sample", "agent_error_kind", "agent_timed_out", "eval_timed_out")
    print(f"{iid}: {dt:.0f}s output_items={n_out} " + " ".join(f"{k}={res.get(k)}" for k in keys), flush=True)
    return res


async def main():
    async with httpx.AsyncClient(timeout=None) as client:
        results = await asyncio.gather(*(one(client, r) for r in rows))
    if args.out:
        with open(args.out, "w") as f:
            for res in results:
                f.write(json.dumps(res) + "\n")


asyncio.run(main())
