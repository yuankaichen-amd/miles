"""Spend rollouts on groups that carry a learning signal (hip-cc RL).

    --dynamic-sampling-filter-path hip_cc_sampling.keep_informative_group
    --data-source-path hip_cc_sampling.TaskPoolDataSource

``keep_informative_group`` replaces ``apply_reward_nonzero_std_filter``. Under GRPO with std
normalization a group's advantages have unit scale whatever its reward spread, so a group whose
spread is no larger than the grader's timing noise trains on noise. An accepted kernel scores
``r = 1 - 1.05/s``; a relative timing error ``e`` moves it by about ``(1 - r) * e``. The filter drops a
group whose reward std is at most ``CC_GROUP_NOISE_K`` times the std that timing noise alone would give
(``CC_GRADER_LOG_SD``, the SD of log speedup between two measurements of one kernel), and every
zero-std group. Each decision is appended to ``CC_TASK_STATS``.

``TaskPoolDataSource`` reads that file (and keeps reading what the filter appends) and skips a task
with probability ``min(CC_TASK_SKIP_CAP, CC_TASK_SKIP_STEP * streak)``, where ``streak`` counts the
task's most recent groups that were dropped in a row. A task whose next group is informative again
returns to full weight. Skipped draws still advance the dataset order, so epochs and resume behave as in
``RolloutDataSourceWithBuffer``.
"""

from __future__ import annotations

import json
import logging
import math
import os
import random
import statistics
import time
from pathlib import Path

from miles.rollout.data_source import RolloutDataSource, RolloutDataSourceWithBuffer
from miles.rollout.filter_hub.base_types import FilterOutput

logger = logging.getLogger("hip_cc_sampling")

MAX_SKIPS_PER_GROUP = 50


def _env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def _episodes(samples) -> list:
    """One entry per episode: a group holds a Sample or a list of an episode's Samples."""
    return [s[0] if isinstance(s, list) else s for s in samples]


def _label(sample) -> dict:
    label = getattr(sample, "label", None)
    if isinstance(label, str) and label.strip().startswith("{"):
        try:
            label = json.loads(label)
        except ValueError:
            label = None
    meta = getattr(sample, "metadata", None) or {}
    out = dict(label) if isinstance(label, dict) else {}
    if "task_id" not in out and isinstance(meta, dict) and "task_id" in meta:
        out["task_id"] = meta["task_id"]
    if "task_id" not in out and isinstance(getattr(sample, "prompt", None), str):
        out["task_id"] = sample.prompt
    return out


def noise_std(rewards: list[float], log_sd: float) -> float:
    """Reward std that timing noise alone gives a group: accepted kernels with r > 0 move by (1 - r) * e."""
    slopes = [1.0 - r for r in rewards if r > 0]
    if not slopes:
        return 0.0
    return log_sd * math.sqrt(sum(x * x for x in slopes) / len(slopes))


def judge(rewards: list[float], k: float, log_sd: float) -> tuple[bool, str | None, float, float]:
    """(keep, drop reason, std, noise std) for one group's episode rewards."""
    std = statistics.stdev(rewards) if len(rewards) > 1 else 0.0
    noise = noise_std(rewards, log_sd)
    if std <= 1e-8:
        return False, f"zero_std_{round(rewards[0], 1)}", std, noise
    if std <= k * noise:
        return False, "noise_std", std, noise
    return True, None, std, noise


def append_stats(path: str | None, record: dict) -> None:
    if not path:
        return
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def keep_informative_group(args, samples, **kwargs) -> FilterOutput:
    episodes = _episodes(samples)
    rewards = [float(s.get_reward_value(args)) for s in episodes]
    keep, reason, std, noise = judge(rewards, _env_float("CC_GROUP_NOISE_K", 1.5),
                                     _env_float("CC_GRADER_LOG_SD", 0.031))
    task = _label(episodes[0]).get("task_id")
    append_stats(os.environ.get("CC_TASK_STATS"), {
        "t": round(time.time(), 1), "task_id": task, "kept": bool(keep), "reason": reason,
        "std": round(std, 5), "noise_std": round(noise, 5), "mean": round(sum(rewards) / len(rewards), 5),
        "n": len(rewards)})
    return FilterOutput(keep=keep, reason=reason)


class TaskStats:
    """Per task, the kept/dropped outcomes of its groups in file order, read incrementally."""

    def __init__(self, path: str | None):
        self.path = Path(path) if path else None
        self.offset = 0
        self.outcomes: dict[str, list[bool]] = {}

    def refresh(self) -> None:
        if self.path is None or not self.path.exists():
            return
        with self.path.open() as f:
            f.seek(self.offset)
            while True:
                line = f.readline()
                if not line.endswith("\n"):
                    break
                self.offset += len(line.encode())
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                if record.get("task_id"):
                    self.outcomes.setdefault(record["task_id"], []).append(bool(record.get("kept")))

    def streak(self, task: str) -> int:
        n = 0
        for kept in reversed(self.outcomes.get(task, ())):
            if kept:
                break
            n += 1
        return n


class TaskPoolDataSource(RolloutDataSourceWithBuffer):
    def __init__(self, args):
        super().__init__(args)
        self.stats = TaskStats(os.environ.get("CC_TASK_STATS"))
        self.step = _env_float("CC_TASK_SKIP_STEP", 0.4)
        self.cap = _env_float("CC_TASK_SKIP_CAP", 0.8)
        self.rng = random.Random(int(os.environ.get("CC_TASK_SKIP_SEED", "0")) or None)
        self.drawn = 0
        self.skipped = 0
        self.stats.refresh()
        logger.info("task pool: %d tasks with recorded groups from %s", len(self.stats.outcomes), self.stats.path)

    def skip_probability(self, task: str | None) -> float:
        return 0.0 if task is None else min(self.cap, self.step * self.stats.streak(task))

    def get_samples(self, num_samples: int):
        samples = self._get_samples_from_buffer(num_samples)
        self.stats.refresh()
        while len(samples) < num_samples:
            for _ in range(MAX_SKIPS_PER_GROUP):
                [group] = RolloutDataSource.get_samples(self, 1)
                self.drawn += 1
                p = self.skip_probability(_label(group[0]).get("task_id"))
                if p <= 0 or self.rng.random() >= p:
                    break
                self.skipped += 1
            samples.append(group)
        if self.drawn and self.drawn % 50 < num_samples:
            logger.info("task pool: drawn %d, skipped %d (%.3f)", self.drawn, self.skipped, self.skipped / self.drawn)
        return samples
