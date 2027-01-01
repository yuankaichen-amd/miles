"""Save the routed experts a weight sync reads, before any quantization, to check what the engines hold afterwards.

Off unless MILES_EXPERT_DUMP_DIR is set. MILES_EXPERT_DUMP_LAYERS and MILES_EXPERT_DUMP_SYNCS (comma-separated, the first
sync is 0) choose what to save: a 397B layer takes 13 GB, and a dumped sync is a little slower.
"""

import os
import re
import threading
from collections.abc import Iterable, Iterator
from pathlib import Path

import torch
import torch.distributed as dist


class ExpertDump:
    def __init__(self, directory: str, layers: Iterable[int], syncs: Iterable[int]) -> None:
        self._directory = Path(directory)
        self._layers = set(layers)
        self._syncs = set(syncs)
        self._sync = -1
        self._batch = 0

    @classmethod
    def from_env(cls) -> "ExpertDump | None":
        directory = os.environ.get("MILES_EXPERT_DUMP_DIR")
        if not directory:
            return None
        layers, syncs = (
            [int(x) for x in os.environ[f"MILES_EXPERT_DUMP_{key}"].split(",")] for key in ("LAYERS", "SYNCS")
        )
        return cls(directory, layers, syncs)

    def start_sync(self) -> None:
        self._sync += 1
        self._batch = 0

    def tee(self, named_params: Iterable[tuple[str, torch.Tensor]]) -> Iterator[tuple[str, torch.Tensor]]:
        """Pass the batch through; write this rank's experts of the chosen layers in the background."""
        kept = {}
        for name, param in named_params:
            layer = re.search(r"decoder\.layers\.(\d+)\.", name)
            if self._sync in self._syncs and layer and int(layer.group(1)) in self._layers:
                kept[name] = param.detach().cpu().clone()
            yield name, param
        if kept:
            path = self._directory / f"sync{self._sync}-rank{dist.get_rank():03d}-batch{self._batch:04d}.pt"
            threading.Thread(target=_save, args=(kept, path)).start()
        self._batch += 1


def _save(tensors: dict[str, torch.Tensor], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    torch.save(tensors, partial)
    partial.rename(path)
