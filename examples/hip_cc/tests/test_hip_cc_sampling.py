"""hip_cc_sampling: the noise-aware group filter and the task-pool skip rule."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent)]

sampling = pytest.importorskip("hip_cc_sampling", exc_type=ImportError)


def test_zero_std_and_noise_level_groups_are_dropped():
    assert sampling.judge([0.0] * 8, 1.5, 0.031)[:2] == (False, "zero_std_0.0")
    # all accepted near 3x: spread of 0.003 is below 1.5x the ~0.011 timing noise
    near = [0.65, 0.651, 0.649, 0.652, 0.648, 0.65, 0.653, 0.647]
    assert sampling.judge(near, 1.5, 0.031)[:2] == (False, "noise_std")
    mixed = [0.0, 0.6, 0.0, 0.55, 0.62, 0.0, 0.4, 0.0]
    assert sampling.judge(mixed, 1.5, 0.031)[0]
    # one kernel just past 1.05x among zeros: its 0.01 is within timing noise
    assert sampling.judge([0.0] * 7 + [0.01], 1.5, 0.031)[:2] == (False, "noise_std")
    assert sampling.judge([0.0] * 7 + [0.3], 1.5, 0.031)[0]


def test_filter_appends_task_stats(tmp_path, monkeypatch):
    stats = tmp_path / "stats.jsonl"
    monkeypatch.setenv("CC_TASK_STATS", str(stats))
    args = SimpleNamespace()

    class S:
        def __init__(self, r):
            self.reward, self.label, self.metadata = r, {"task_id": "t2h/a/b"}, {}

        def get_reward_value(self, args):
            return self.reward

    out = sampling.keep_informative_group(args, [[S(0.5)], [S(0.5)]] + [S(0.5)] * 6)
    assert not out.keep
    record = json.loads(stats.read_text())
    assert record["task_id"] == "t2h/a/b" and record["kept"] is False and record["n"] == 8


def test_task_stats_streak_and_incremental_read(tmp_path):
    path = tmp_path / "stats.jsonl"
    rows = [("a", False), ("a", True), ("a", False), ("a", False), ("b", True)]
    path.write_text("".join(json.dumps({"task_id": t, "kept": k}) + "\n" for t, k in rows))
    stats = sampling.TaskStats(str(path))
    stats.refresh()
    assert stats.streak("a") == 2 and stats.streak("b") == 0 and stats.streak("c") == 0
    with path.open("a") as f:
        f.write(json.dumps({"task_id": "a", "kept": True}) + "\n" + '{"task_id": "b", "ke')
    stats.refresh()
    assert stats.streak("a") == 0 and len(stats.outcomes["b"]) == 1
