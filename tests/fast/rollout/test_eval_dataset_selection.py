"""run_eval_datasets picks datasets by interval, or exactly the named ones (the resume eval)."""

import asyncio
from types import SimpleNamespace

from miles.rollout.inference_rollout import inference_rollout_eval as ev
from miles.utils.eval_config import EvalDatasetConfig


def _run(monkeypatch, rollout_id, datasets=None):
    args = SimpleNamespace(
        group_rm=False,
        num_rollout=140,
        eval_datasets=[
            EvalDatasetConfig(name="eval128", path="a.jsonl"),
            EvalDatasetConfig(name="heldout", path="b.jsonl", interval=60),
            EvalDatasetConfig(name="aka38", path="c.jsonl", at_resume=True),
        ],
    )

    async def fake_single(state, cfg, cache):
        return {cfg.name: {"rewards": []}}

    monkeypatch.setattr(ev, "eval_rollout_single_dataset", fake_single)
    return set(asyncio.run(ev.run_eval_datasets(SimpleNamespace(args=args), {}, rollout_id, datasets)))


def test_interval_selection_is_unchanged(monkeypatch):
    assert _run(monkeypatch, 79) == {"eval128", "aka38"}
    assert _run(monkeypatch, 119) == {"eval128", "heldout", "aka38"}


def test_named_datasets_ignore_intervals(monkeypatch):
    assert _run(monkeypatch, 77, ("aka38",)) == {"aka38"}
    assert _run(monkeypatch, 77, ("heldout",)) == {"heldout"}
