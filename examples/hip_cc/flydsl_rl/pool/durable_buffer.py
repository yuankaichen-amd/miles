"""Durable episode buffer: finished groups survive trainer restarts.

Loaded with ``--custom-async-data-buffer-path flydsl_rl.pool.durable_buffer.DurableDataBuffer``.
Same filters, order and staleness handling as ``DefaultDataBuffer``; additionally every group that
passes the put-time filters is written to NFS before it becomes consumable, and the next trainer
process reloads the ones no saved step trained on.

Layout under ``MILES_DURABLE_BUFFER_DIR`` (default ``<--save>/durable_buffer``)::

    groups/<gid>.pt              finished, not yet consumed
    consumed/<rollout_id>/<gid>.pt   taken by the drain of that step (rename = at-most-once)
    dropped/<reason>/<gid>.pt    stale or lost-branch on reload, kept for audit until pruned
    index.jsonl                  one line per written group (task id, rewards, versions)

Versions on disk are global: ``G = start_rollout_id - 1 + local_version``. The trainer's weight
version counts pushes from 1 in every process, so local versions are not comparable across chunks.

Reload rule for a process resuming from checkpoint iteration K (``start_rollout_id = K + 1``):

- ``consumed/<r>`` with r <= K: trained by a saved step, final; pruned.
- ``consumed/<r>`` with r > K: trained by a step that was lost; returned to ``groups/``.
- A group is carried only if all its sample indices are below the ``sample_index`` saved with
  iteration K's data-source state. Those prompts count as drawn in the restored sampler; later
  ones will be drawn again, so their groups go to ``dropped/lost_branch``.
- Carried groups older than ``MILES_DURABLE_MAX_STALENESS`` (default 4) global versions at
  consumption go to ``dropped/stale`` through the usual unused-samples handler.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import socket
import time
import uuid
from dataclasses import replace

import numpy as np

import torch

from miles.rollout.fully_async_data_buffer import (
    DataBufferConstructorInput,
    DataBufferInput,
    DefaultDataBuffer,
    first_sample,
)
from miles.rollout.filter_hub.base_types import iter_samples
from miles.rollout.filter_hub.common_filters import group_weight_version_stats
from miles.utils.types import Sample, WeightVersionSpan, WeightVersionsPerCall

logger = logging.getLogger(__name__)

FORMAT_VERSION = 1


def _latest_iteration(ckpt_dir: str | None) -> int | None:
    if not ckpt_dir:
        return None
    path = os.path.join(ckpt_dir, "latest_checkpointed_iteration.txt")
    try:
        with open(path) as f:
            text = f.read().strip()
    except FileNotFoundError:
        return None
    return int(text) if text.isdigit() else None


def _saved_sample_index(ckpt_dir: str, iteration: int) -> int | None:
    path = os.path.join(ckpt_dir, f"rollout/global_dataset_state_dict_{iteration}.pt")
    if not os.path.exists(path):
        return None
    return int(torch.load(path, weights_only=False).get("sample_index", 0))


def _shift_versions(sample: Sample, delta: int, *, floor: int | None = None) -> Sample:
    return _remap_versions(sample, lambda v: v + delta if floor is None else max(v + delta, floor))


def _remap_versions(sample: Sample, fn) -> Sample:
    calls = []
    for call in sample.weight_versions:
        spans = []
        for span in call.spans:
            if str(span.version).isdigit():
                span = replace(span, version=str(fn(int(span.version))))
            spans.append(span)
        calls.append(WeightVersionsPerCall(spans=spans))
    out = Sample.from_dict(sample.to_dict())
    out.weight_versions = calls
    return out


def _pack(d: dict) -> dict:
    """Routed-expert ids (< 288 here) are stored as uint16 and restored to their original dtype on load."""
    arr = d.get("rollout_routed_experts")
    if isinstance(arr, np.ndarray) and arr.dtype != np.uint16 and arr.size and arr.min() >= 0 and arr.max() < 65536:
        d = dict(d, rollout_routed_experts=arr.astype(np.uint16), _rre_dtype=str(arr.dtype))
    return d


def _unpack(d: dict) -> dict:
    if "_rre_dtype" in d:
        d = dict(d)
        dtype = d.pop("_rre_dtype")
        d["rollout_routed_experts"] = d["rollout_routed_experts"].astype(dtype)
    return d


def _map_group(group, fn):
    return [[fn(s) for s in item] if isinstance(item, list) else fn(item) for item in group]


def _fsync_write(path: str, payload) -> int:
    tmp = f"{path}.tmp.{socket.gethostname()}.{os.getpid()}"
    with open(tmp, "wb") as f:
        torch.save(payload, f)
        f.flush()
        os.fsync(f.fileno())
    size = os.path.getsize(tmp)
    os.rename(tmp, path)
    return size


def persist_group(root: str, entry: DataBufferInput, offset: int, gid: str | None = None) -> tuple[str, int, int | None]:
    """Write one finished group to ``root/groups/<gid>.pt`` (versions shifted by ``offset`` to global) and append
    its index line. Returns (gid, bytes, global oldest version)."""
    t0 = time.time()
    samples = list(iter_samples(entry.group))
    indices = [int(s.index) for s in samples if s.index is not None]
    gid = gid or f"i{min(indices) if indices else 0:010d}-{uuid.uuid4().hex[:8]}"
    to_global = lambda s: _shift_versions(s, offset)  # noqa: E731
    stats = group_weight_version_stats(entry.group)
    global_oldest = None if stats.oldest_version is None else stats.oldest_version + offset
    global_newest = None if stats.newest_version is None else stats.newest_version + offset
    versions = sorted({int(sp.version) + offset for s in samples for sp in s.all_weight_version_spans if str(sp.version).isdigit()})
    writer = f"{socket.gethostname()}:{os.getpid()}:{os.environ.get('SLURM_JOB_ID', '')}"
    payload = {
        "format": FORMAT_VERSION,
        "gid": gid,
        "t_done": t0,
        "writer": writer,
        "sample_indices": indices,
        "global_oldest": global_oldest,
        "global_versions": versions,
        "group": [
            [_pack(to_global(x).to_dict()) for x in item] if isinstance(item, list) else _pack(to_global(item).to_dict())
            for item in entry.group
        ],
        "prompt_group": [s.to_dict() for s in entry.prompt_group],
    }
    size = _fsync_write(os.path.join(root, "groups", f"{gid}.pt"), payload)
    first = first_sample(entry.group)
    meta = first.metadata if isinstance(first.metadata, dict) else {}
    line = {
        "gid": gid,
        "group_index": first.group_index,
        "task_id": next((meta[k] for k in ("task_id", "instance_id", "task", "name") if k in meta), None),
        "label": str(first.label)[:200] if first.label is not None else None,
        "rewards": [s.reward for s in samples],
        "global_oldest": global_oldest,
        "global_newest": global_newest,
        "bytes": size,
        "t_done": t0,
        "writer": writer,
    }
    with open(os.path.join(root, "index.jsonl"), "a") as f:
        f.write(json.dumps(line, default=str) + "\n")
    return gid, size, global_oldest


def load_group(payload: dict, delta: int, remap=None) -> DataBufferInput:
    """Rebuild a DataBufferInput from a group file, shifting versions by ``delta`` (global -> local, floor 0), or
    mapping each through ``remap`` when given."""
    group = _map_group(
        [
            Sample.from_dict(_unpack(d)) if isinstance(d, dict) else [Sample.from_dict(_unpack(x)) for x in d]
            for d in payload["group"]
        ],
        (lambda s: _remap_versions(s, remap)) if remap is not None else (lambda s: _shift_versions(s, delta, floor=0)),
    )
    prompt_group = [Sample.from_dict(d) for d in payload["prompt_group"]]
    return DataBufferInput(prompt_group=prompt_group, group=group)


class DurableDataBuffer(DefaultDataBuffer):
    def __init__(self, input: DataBufferConstructorInput):
        super().__init__(input)
        args = input.args
        self._ckpt_dir = getattr(args, "save", None) or getattr(args, "load", None)
        self._dir = os.environ.get("MILES_DURABLE_BUFFER_DIR") or os.path.join(self._ckpt_dir, "durable_buffer")
        self._max_carried_staleness = int(os.environ.get("MILES_DURABLE_MAX_STALENESS", "4"))
        for sub in ("groups", "consumed", "dropped"):
            os.makedirs(os.path.join(self._dir, sub), exist_ok=True)

        loaded = _latest_iteration(self._ckpt_dir)
        self._loaded_iteration = loaded
        self._start_rollout_id = (loaded + 1) if loaded is not None else 0
        # global version = local + _offset; the step a local version v trains is v + _rollout_offset. They are equal
        # here; the pool's consumer versions by publish counter instead.
        self._offset = self._start_rollout_id - 1
        self._rollout_offset = self._start_rollout_id - 1
        self._pruned_through = loaded

        self._gid_of: dict[int, str] = {}  # id(DataBufferInput) -> gid
        self._carried_global_oldest: dict[int, int] = {}  # id(entry) -> oldest global version
        self._metric_written = 0
        self._metric_write_bytes = 0
        self._metric_write_s = 0.0
        self._metric_carried_dropped_stale = 0
        self._metric_claim_misses = 0
        self._reload_stats: dict[str, int] = {}
        self._reload()

    # ------------------------------------------------------------------ paths

    def _p(self, *parts: str) -> str:
        return os.path.join(self._dir, *parts)

    # ----------------------------------------------------------------- reload

    def _reload(self) -> None:
        stats = {"returned_lost_steps": 0, "pruned_consumed_dirs": 0, "carried": 0, "dropped_lost_branch": 0}
        K = self._loaded_iteration
        consumed_root = self._p("consumed")
        for name in sorted(os.listdir(consumed_root)):
            if not name.isdigit():
                continue
            r = int(name)
            src_dir = os.path.join(consumed_root, name)
            if K is not None and r <= K:
                shutil.rmtree(src_dir, ignore_errors=True)
                stats["pruned_consumed_dirs"] += 1
                continue
            for fname in os.listdir(src_dir):
                if fname.endswith(".pt") and self._move(fname, os.path.join("consumed", name), "groups"):
                    stats["returned_lost_steps"] += 1
            shutil.rmtree(src_dir, ignore_errors=True)

        saved_index = _saved_sample_index(self._ckpt_dir, K) if K is not None else None
        records = []
        for fname in os.listdir(self._p("groups")):
            path = self._p("groups", fname)
            if not fname.endswith(".pt"):
                if ".pt.tmp." in fname:
                    os.remove(path)  # a writer died mid-write
                continue
            try:
                payload = torch.load(path, weights_only=False)
            except FileNotFoundError:
                continue
            records.append((payload["t_done"], fname, payload))
        records.sort()

        for _, fname, payload in records:
            indices = payload["sample_indices"]
            if saved_index is None or max(indices) >= saved_index:
                self._move(fname, "groups", os.path.join("dropped", "lost_branch"))
                stats["dropped_lost_branch"] += 1
                continue
            entry = load_group(payload, -self._offset)
            self._gid_of[id(entry)] = payload["gid"]
            if payload.get("global_oldest") is not None:
                self._carried_global_oldest[id(entry)] = payload["global_oldest"]
            self._buffer.append(entry)
            stats["carried"] += 1

        self._reload_stats = stats
        logger.info(
            "durable buffer %s: loaded iteration %s, saved sample_index %s, %s", self._dir, K, saved_index, stats
        )

    def _move(self, fname: str, src: str, dst: str) -> bool:
        os.makedirs(self._p(dst), exist_ok=True)
        try:
            os.rename(self._p(src, fname), self._p(dst, fname))
            return True
        except FileNotFoundError:
            return False

    # -------------------------------------------------------------------- put

    async def put(self, input: DataBufferInput) -> None:
        if not self._preput_filter(input):
            return
        await asyncio.to_thread(self._persist, input)
        async with self._cond:
            while len(self._buffer) >= self._capacity:
                await self._cond.wait()
            self._buffer.append(input)
            self._cond.notify_all()

    def _persist(self, entry: DataBufferInput) -> None:
        t0 = time.time()
        gid, size, _ = persist_group(self._dir, entry, self._offset)
        self._gid_of[id(entry)] = gid
        self._metric_written += 1
        self._metric_write_bytes += size
        self._metric_write_s += time.time() - t0

    # -------------------------------------------------------------------- get

    async def get(self, current_version: int | None = None, **context) -> DataBufferInput:
        while True:
            entry = await super().get(current_version=current_version, **context)
            key = id(entry)
            gid = self._gid_of.pop(key, None)
            carried_oldest = self._carried_global_oldest.pop(key, None)
            if gid is None:
                return entry
            current_global = None if current_version is None else int(current_version) + self._offset
            if (
                carried_oldest is not None
                and current_global is not None
                and current_global - carried_oldest > self._max_carried_staleness
            ):
                await asyncio.to_thread(self._move, f"{gid}.pt", "groups", os.path.join("dropped", "stale"))
                self._metric_carried_dropped_stale += 1
                self._unused_handler_fn(entry.prompt_group)
                continue
            rollout_id = (
                int(current_version) + self._rollout_offset if current_version is not None else self._start_rollout_id
            )
            ok = await asyncio.to_thread(self._claim, gid, rollout_id)
            if not ok:
                self._metric_claim_misses += 1
                continue
            return entry

    def _claim(self, gid: str, rollout_id: int) -> bool:
        self._maybe_prune()
        return self._move(f"{gid}.pt", "groups", os.path.join("consumed", str(rollout_id)))

    def _maybe_prune(self) -> None:
        latest = _latest_iteration(self._ckpt_dir)
        if latest is None or (self._pruned_through is not None and latest <= self._pruned_through):
            return
        root = self._p("consumed")
        for name in os.listdir(root):
            if name.isdigit() and int(name) <= latest:
                shutil.rmtree(os.path.join(root, name), ignore_errors=True)
        self._pruned_through = latest

    # ---------------------------------------------------------------- metrics

    def get_metrics(self, trainer_model_id: str | None = None) -> dict[str, float]:
        metrics = super().get_metrics(trainer_model_id)
        prefix = "rollout/durable/"
        metrics.update(
            {
                f"{prefix}written_groups": self._metric_written,
                f"{prefix}write_gb": self._metric_write_bytes / 1e9,
                f"{prefix}write_s": self._metric_write_s,
                f"{prefix}carried_dropped_stale": self._metric_carried_dropped_stale,
                f"{prefix}claim_misses": self._metric_claim_misses,
            }
        )
        if self._reload_stats:
            metrics.update({f"{prefix}reload_{k}": v for k, v in self._reload_stats.items()})
            self._reload_stats = {}
        self._metric_written = self._metric_write_bytes = 0
        self._metric_write_s = 0.0
        self._metric_carried_dropped_stale = self._metric_claim_misses = 0
        return metrics
