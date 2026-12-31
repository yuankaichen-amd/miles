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


def pool_key(label: dict) -> str | None:
    """The task-pool unit: a seeded row (optimize/repair) is its own unit, apart from the task's from-scratch row."""
    return label.get("seed_id") or label.get("task_id")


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
    if std <= _env_float("CC_GROUP_MIN_STD", 0.0):
        return False, "low_std", std, noise
    if std <= k * noise:
        return False, "noise_std", std, noise
    return True, None, std, noise


def append_stats(path: str | None, record: dict) -> None:
    if not path:
        return
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def judge_slopes(rewards: list[float], slopes: list[float], k: float, log_sd: float
                 ) -> tuple[bool, str | None, float, float]:
    """``judge`` for the log-speedup reward: an episode's timing-noise sensitivity is its own slope."""
    std = statistics.stdev(rewards) if len(rewards) > 1 else 0.0
    moving = [x for x in slopes if x > 0]
    noise = log_sd * math.sqrt(sum(x * x for x in moving) / len(moving)) if moving else 0.0
    if std <= 1e-8:
        return False, f"zero_std_{round(rewards[0], 1)}", std, noise
    if std <= _env_float("CC_GROUP_MIN_STD", 0.0):
        return False, "low_std", std, noise
    if std <= k * noise:
        return False, "noise_std", std, noise
    return True, None, std, noise


_SCHEDULE = None


def _schedule():
    global _SCHEDULE
    if _SCHEDULE is None and os.environ.get("CC_SCHEDULE_FILE"):
        from hip_cc_schedule import Schedule  # noqa: PLC0415

        _SCHEDULE = Schedule(os.environ["CC_SCHEDULE_FILE"])
    return _SCHEDULE


def _members(samples) -> list[list]:
    return [s if isinstance(s, list) else [s] for s in samples]


def apply_call_bonus(args, samples) -> tuple[list[float], float]:
    """Adds the gated call bonus (hip_cc_reward.add_call_bonus) to every sample of each episode in the group."""
    import hip_cc_reward  # noqa: PLC0415

    schedule = _schedule()
    lam = schedule.lam() if schedule is not None else 0.0
    members = _members(samples)
    entries = []
    for group in members:
        meta = group[0].metadata or {}
        # Idempotent: a group judged twice gets the bonus once.
        base = float(group[0].get_reward_value(args)) - float(meta.get("hip_cc_bonus") or 0.0)
        entries.append({"reward": base,
                        "r_task": float(meta.get("hip_cc_r_task") or 0.0), "calls": meta.get("hip_cc_calls")})
    rewards = hip_cc_reward.add_call_bonus(entries, lam, _env_float("CC_BONUS_GATE", 0.05))
    for group, entry, reward in zip(members, entries, rewards, strict=True):
        bonus = round(reward - entry["reward"], 6)
        for s in group:
            s.reward = reward
            s.metadata = {**(s.metadata or {}), "hip_cc_bonus": bonus}
    return rewards, lam


def keep_informative_group(args, samples, **kwargs) -> FilterOutput:
    episodes = _episodes(samples)
    log_reward = os.environ.get("CC_REWARD", "legacy") in ("log", "hybrid")
    lam = None
    if log_reward:
        rewards, lam = apply_call_bonus(args, samples)
        slopes = [float((s.metadata or {}).get("hip_cc_slope") or 0.0) for s in episodes]
        keep, reason, std, noise = judge_slopes(rewards, slopes, _env_float("CC_GROUP_NOISE_K", 1.5),
                                                _env_float("CC_GRADER_LOG_SD", 0.031))
    else:
        rewards = [float(s.get_reward_value(args)) for s in episodes]
        keep, reason, std, noise = judge(rewards, _env_float("CC_GROUP_NOISE_K", 1.5),
                                         _env_float("CC_GRADER_LOG_SD", 0.031))
    label = _label(episodes[0])
    task = label.get("task_id")
    record = {"t": round(time.time(), 1), "task_id": task, "kept": bool(keep), "reason": reason,
              "std": round(std, 5), "noise_std": round(noise, 5), "mean": round(sum(rewards) / len(rewards), 5),
              "n": len(rewards)}
    if lam is not None:
        record["lambda"] = round(lam, 5)
    if label.get("seed_id"):
        record["key"] = label["seed_id"]
    append_stats(os.environ.get("CC_TASK_STATS"), record)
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
                key = record.get("key") or record.get("task_id")
                if key:
                    self.outcomes.setdefault(key, []).append(bool(record.get("kept")))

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

    def load(self, rollout_id=None):
        super().load(rollout_id)
        try:
            # The run snapshot (run_glm53_hip_cc_rl.sbatch) copies durable_buffer.py next to this file.
            from durable_buffer import advance_past_carried
        except ImportError:
            from flydsl_rl.pool.durable_buffer import advance_past_carried

        advance_past_carried(self, rollout_id)

    def skip_probability(self, task: str | None) -> float:
        return 0.0 if task is None else min(self.cap, self.step * self.stats.streak(task))

    def get_samples(self, num_samples: int):
        samples = self._get_samples_from_buffer(num_samples)
        self.stats.refresh()
        while len(samples) < num_samples:
            for _ in range(MAX_SKIPS_PER_GROUP):
                [group] = RolloutDataSource.get_samples(self, 1)
                self.drawn += 1
                p = self.skip_probability(pool_key(_label(group[0])))
                if p <= 0 or self.rng.random() >= p:
                    break
                self.skipped += 1
            samples.append(group)
        if self.drawn and self.drawn % 50 < num_samples:
            logger.info("task pool: drawn %d, skipped %d (%.3f)", self.drawn, self.skipped, self.skipped / self.drawn)
        return samples
