"""Offline flydsl-val score from a re-eval driver's episodes.jsonl, in the in-loop eval's two numbers.

- eval/flydsl-val: mean reward per training sample, a missing reward counted as 0 (miles/ray/rollout/metrics.py).
  The driver keeps no samples, so an episode's session leaves stand in for its sample count.
- episode_raw_reward: mean reward per episode over episodes with a reward.

  python3 score_offline_eval.py <out>/<arm>/episodes.jsonl [more.jsonl ...]
"""
import json
import sys


def main(paths: list[str]) -> None:
    episodes: dict[tuple[str, int], dict] = {}
    for path in paths:
        for line in open(path):
            try:
                record = json.loads(line)
            except ValueError:
                continue
            key = (record["task_id"], int(record["sample"]))
            if "dropped" not in record or key not in episodes:
                episodes[key] = record
    rewards = [r.get("reward") if "dropped" not in r else None for r in episodes.values()]
    weights = [max(1, (r.get("session") or {}).get("leaves") or 1) for r in episodes.values()]
    graded = [x for x in rewards if isinstance(x, (int, float))]
    samples = sum(weights)
    print(json.dumps({
        "episodes": len(episodes), "tasks": len({k[0] for k in episodes}), "graded": len(graded),
        "dropped": len(episodes) - len(graded), "samples": samples,
        "eval/flydsl-val": round(sum((x or 0.0) * w for x, w in zip(rewards, weights)) / samples, 4) if samples else None,
        "episode_raw_reward": round(sum(graded) / len(graded), 4) if graded else None,
        "correct": round(sum(bool(r.get("hip_cc_correct")) for r in episodes.values()) / len(episodes), 4)
        if episodes else None,
    }, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
