import threading

import torch

from miles.backends.megatron_utils.update_weight import expert_dump
from miles.backends.megatron_utils.update_weight.expert_dump import ExpertDump


def _params(value: float) -> list[tuple[str, torch.Tensor]]:
    return [
        (f"module.module.decoder.layers.{layer}.mlp.experts.linear_fc1.weight3", torch.full((4, 2), value))
        for layer in (1, 11)
    ]


def test_dump_saves_only_chosen_layers_and_syncs_and_passes_params_through(tmp_path, monkeypatch):
    monkeypatch.setenv("MILES_EXPERT_DUMP_DIR", str(tmp_path))
    monkeypatch.setenv("MILES_EXPERT_DUMP_LAYERS", "1")
    monkeypatch.setenv("MILES_EXPERT_DUMP_SYNCS", "1")
    monkeypatch.setattr(expert_dump.dist, "get_rank", lambda: 5)
    dump = ExpertDump.from_env()

    for sync in range(3):
        dump.start_sync()
        params = _params(sync)
        assert [p is q for (_, p), (_, q) in zip(dump.tee(params), params, strict=True)] == [True, True]
    for thread in threading.enumerate():
        if thread is not threading.current_thread() and not thread.daemon:
            thread.join()

    (path,) = tmp_path.iterdir()
    assert path.name == "sync1-rank005-batch0000.pt"
    saved = torch.load(path)
    assert list(saved) == ["module.module.decoder.layers.1.mlp.experts.linear_fc1.weight3"]
    assert (next(iter(saved.values())) == 1).all()


def test_dump_is_off_by_default(monkeypatch):
    monkeypatch.delenv("MILES_EXPERT_DUMP_DIR", raising=False)
    assert ExpertDump.from_env() is None
