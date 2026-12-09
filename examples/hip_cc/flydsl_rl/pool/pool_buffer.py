"""Persistent rollout pool: miles plug-ins for the cell jobs (producers) and the trainer job (consumer).

Cell job (``--debug-rollout-only``)::

    --data-source-path flydsl_rl.pool.pool_buffer.PoolClaimDataSource
    --custom-async-data-buffer-path flydsl_rl.pool.pool_buffer.CellPublishBuffer
    --rollout-function-path flydsl_rl.pool.pool_buffer.CellRolloutFn

Trainer job::

    --rollout-function-path flydsl_rl.pool.pool_buffer.PoolConsumerRolloutFn

Environment: ``POOL_ROOT`` (the PoolStore directory), ``POOL_CELL_ID`` (cells), ``POOL_MAX_READY_GROUPS`` (cells
stop publishing above it; default 4 batches), ``POOL_DRAIN_AT`` / ``POOL_RELEASE_AT`` (unix times; cells stop
submitting at the first and release their claims and leave at the second), ``MILES_DURABLE_MAX_STALENESS``.

Versions: engine weight versions in the pool are the store's publish counter P, so cells write groups with
offset 0. The trainer's weight updater starts counting at base (``MILES_INITIAL_WEIGHT_VERSION``, the publish
counter when the trainer started), so the driver, the engines and the groups all carry P, and the step being
trained at version P is P - base + start_rollout_id - 1. ``train_pool.py`` records each publish in the store
before the push that carries it, so a publish counter never names two different sets of weights.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import time

import torch

from flydsl_rl.pool.durable_buffer import (
    DurableDataBuffer,
    _latest_iteration,
    load_group,
    persist_group,
)
from flydsl_rl.pool.store import PoolStore
from hip_cc_sampling import MAX_SKIPS_PER_GROUP, TaskPoolDataSource, TaskStats, _label
from miles.rollout.data_source import RolloutDataSource
from miles.rollout.fully_async_data_buffer import DataBufferConstructorInput, DataBufferInput, DefaultDataBuffer
from miles.rollout.fully_async_rollout import FullyAsyncRolloutFn

logger = logging.getLogger(__name__)

CLAIM_EPOCH = 0  # claims are keyed by the data source's global sample_group_index, which never repeats


def _store() -> PoolStore:
    return PoolStore(os.environ["POOL_ROOT"], lease_s=float(os.environ.get("POOL_LEASE_S", "7200")))


def pool_publish_base(pool: PoolStore) -> int:
    """The publish counter when this trainer job started. The consumer is built after the job's first push, so
    the live counter is already past it; the launcher pins it in MILES_INITIAL_WEIGHT_VERSION."""
    env = os.environ.get("MILES_INITIAL_WEIGHT_VERSION")
    if env is None:
        return pool.current_publish()
    base = int(env)
    if base > pool.current_publish():
        raise RuntimeError(f"MILES_INITIAL_WEIGHT_VERSION={base} is past the pool's publish {pool.current_publish()}")
    return base


def _cell() -> str:
    return os.environ["POOL_CELL_ID"]


# ============================================================== cell side


class PoolTaskStats(TaskStats):
    """TaskStats over every cell's file in ``<POOL_ROOT>/task-stats/`` (plus seed files from the single-job run),
    each read incrementally. Each cell appends only to its own file: appends from several NFS clients to one file
    can overwrite each other. A task's outcomes are kept in time order across files."""

    def __init__(self, root: str, seeds: list[str] = ()):
        super().__init__(None)
        self.root = root
        self.seeds = [p for p in seeds if p]
        self.offsets: dict[str, int] = {}
        self._timed: dict[str, list[tuple[float, bool]]] = {}

    def refresh(self) -> None:
        paths = list(self.seeds)
        if os.path.isdir(self.root):
            paths += [os.path.join(self.root, n) for n in sorted(os.listdir(self.root)) if n.endswith(".jsonl")]
        changed = set()
        for path in paths:
            try:
                f = open(path)
            except FileNotFoundError:
                continue
            with f:
                f.seek(self.offsets.get(path, 0))
                while True:
                    line = f.readline()
                    if not line.endswith("\n"):
                        break
                    self.offsets[path] = self.offsets.get(path, 0) + len(line.encode())
                    try:
                        record = json.loads(line)
                    except ValueError:
                        continue
                    if task := record.get("task_id"):
                        self._timed.setdefault(task, []).append((float(record.get("t") or 0.0), bool(record.get("kept"))))
                        changed.add(task)
        for task in changed:
            self._timed[task].sort(key=lambda x: x[0])
            self.outcomes[task] = [kept for _, kept in self._timed[task]]


class PoolClaimDataSource(TaskPoolDataSource):
    """TaskPoolDataSource over the pool: every cell walks the same prompt order from the pool's data state and
    keeps only prompts it claims. A prompt the task-skip draw passes over is marked done, so no other cell takes it
    either, exactly as a skipped draw is used up in the single-job run."""

    def __init__(self, args):
        super().__init__(args)
        self._pool = _store()
        self._cell_id = _cell()
        self.stats = PoolTaskStats(self._pool.p("task-stats"), os.environ.get("POOL_TASK_STATS_SEED", "").split(":"))
        self.stats.refresh()
        self.claim_skipped = 0

    def load(self, rollout_id=None):
        path = self._pool.p("data_state.pt")
        if not os.path.exists(path):
            logger.info("pool data source: no %s, starting from a fresh order", path)
            return
        state = torch.load(path, weights_only=False)
        for k in ("sample_offset", "epoch_id", "sample_group_index", "sample_index"):
            setattr(self, k, int(state.get(k, 0)))
        if self.args.rollout_global_dataset and self.args.rollout_shuffle:
            self.dataset.shuffle(self.epoch_id)
        logger.info("pool data source: starting from %s", {k: state.get(k) for k in ("epoch_id", "sample_group_index")})

    def save(self, rollout_id):
        pass

    def _draw_claimed(self):
        while True:
            [group] = RolloutDataSource.get_samples(self, 1)
            if self._pool.try_claim(CLAIM_EPOCH, group[0].group_index, self._cell_id):
                return group
            self.claim_skipped += 1

    def get_samples(self, num_samples):
        out = []
        self.stats.refresh()
        while len(out) < num_samples:
            recycled = self._get_samples_from_buffer(1)
            if recycled:
                group = recycled[0]
                gidx = group[0].group_index
                if self._pool.holds(CLAIM_EPOCH, gidx, self._cell_id) or self._pool.try_claim(CLAIM_EPOCH, gidx, self._cell_id):
                    out.append(group)
                continue
            for i in range(MAX_SKIPS_PER_GROUP):
                group = self._draw_claimed()
                self.drawn += 1
                p = self.skip_probability(_label(group[0]).get("task_id"))
                if p <= 0 or self.rng.random() >= p:
                    break
                self.skipped += 1
                if i < MAX_SKIPS_PER_GROUP - 1:  # the last draw is kept even when skipped, as in TaskPoolDataSource
                    self._pool.mark_done(CLAIM_EPOCH, group[0].group_index, self._cell_id)
            out.append(group)
        return out


class CellPublishBuffer(DefaultDataBuffer):
    """Publishes every finished group to the pool store, exactly once per prompt, and blocks the producer while
    the store already holds ``POOL_MAX_READY_GROUPS``. Nothing is consumed locally."""

    def __init__(self, input: DataBufferConstructorInput):
        self._recycled = False
        inner = input.unused_handler_fn

        def on_unused(prompt_group):
            self._recycled = True
            inner(prompt_group)

        super().__init__(DataBufferConstructorInput(args=input.args, unused_handler_fn=on_unused))
        self._pool = _store()
        self._cell_id = _cell()
        self._max_ready = int(os.environ.get("POOL_MAX_READY_GROUPS", str(4 * input.args.rollout_batch_size)))
        self.published = self.duplicates = self.filtered = 0

    async def put(self, input: DataBufferInput) -> None:
        gidx = input.prompt_group[0].group_index
        self._recycled = False
        keep = self._preput_filter(input)
        if not keep:
            if not self._recycled:
                # dropped by a filter: the prompt is used up, exactly as in the single-job layout
                await asyncio.to_thread(self._pool.mark_done, CLAIM_EPOCH, gidx, self._cell_id)
                self.filtered += 1
            return
        if await asyncio.to_thread(self._pool.mark_done, CLAIM_EPOCH, gidx, self._cell_id):
            await asyncio.to_thread(persist_group, self._pool.root, input, 0, f"g{gidx:010d}")
            self.published += 1
        else:
            self.duplicates += 1
        while await asyncio.to_thread(self._pool.backpressure, self._max_ready):
            await asyncio.sleep(10)

    async def get(self, current_version=None, **_):
        raise RuntimeError("cell buffers publish to the pool store; nothing consumes them locally")


class CellRolloutFn(FullyAsyncRolloutFn):
    """Runs the usual fully-async producer forever; never returns a batch. Drains and leaves on schedule."""

    async def __call__(self, input):
        if input.evaluation:
            return await super().__call__(input)
        if self._worker is None:
            self._output = CellPublishBuffer(
                DataBufferConstructorInput(args=self.args, unused_handler_fn=self._handle_unused)
            )
            # engines that loaded weights from disk report "default" until the trainer's first push reaches them,
            # and the trainer rejects such samples; generate only once every engine carries a publish counter
            self._producer_resumed.clear()
            self._worker = asyncio.create_task(self._worker_loop())
            self._lifecycle = asyncio.create_task(self._lifecycle_loop())
            logger.info("pool cell %s: producer started", _cell())
        await asyncio.wait({self._worker, self._lifecycle}, return_when=asyncio.FIRST_COMPLETED)
        for t in (self._worker, self._lifecycle):
            if t.done() and t.exception() is not None:
                raise t.exception()
        raise SystemExit(0)

    async def _lifecycle_loop(self) -> None:
        pool, cell = _store(), _cell()
        drain_at = float(os.environ.get("POOL_DRAIN_AT", "inf"))
        release_at = float(os.environ.get("POOL_RELEASE_AT", "inf"))
        info = {"job": os.environ.get("SLURM_JOB_ID", ""), "nodes": os.environ.get("SLURM_JOB_NODELIST", "")}
        engines = [u for u in os.environ.get("POOL_ENGINE_URLS", "").split(",") if u]
        if not engines:
            from miles.rollout.inference_rollout.inference_rollout_train import get_worker_urls

            engines = list(await get_worker_urls(self.args))
        logger.info("pool cell %s: engines %s", cell, engines)
        hosts = {u: u.split("://")[-1].replace(":", "_").replace("/", "") for u in engines}
        await asyncio.to_thread(pool.heartbeat_cell, cell, state="run", drain_at=drain_at, **info)
        for url, host in hosts.items():
            await asyncio.to_thread(pool.register_engine, cell, host, url=url, state="ready")
        while True:
            now = time.time()
            state = "run" if now < drain_at else "drain"
            if now >= release_at:
                for host in hosts.values():
                    await asyncio.to_thread(pool.set_engine_state, cell, host, state="gone")
                n = await asyncio.to_thread(pool.release_cell, cell)
                await asyncio.to_thread(pool.heartbeat_cell, cell, state="gone", released=n, **info)
                logger.info("pool cell %s: released %d claims and left", cell, n)
                return
            if state == "drain" and self._producer_resumed.is_set():
                self._producer_resumed.clear()
                logger.info("pool cell %s: draining (no new submissions)", cell)
            elif state == "run" and not self._producer_resumed.is_set():
                versions = await _engine_versions(engines)
                if versions and all(v is not None and v.isdigit() for v in versions):
                    self._producer_resumed.set()
                    logger.info("pool cell %s: engines at publish %s, producing", cell, sorted(set(versions)))
            buf = self._output
            await asyncio.to_thread(
                pool.heartbeat_cell,
                cell,
                state=state,
                drain_at=drain_at,
                published=getattr(buf, "published", 0),
                duplicates=getattr(buf, "duplicates", 0),
                filtered=getattr(buf, "filtered", 0),
                claim_skipped=getattr(self.data_source, "claim_skipped", 0),
                task_skipped=getattr(self.data_source, "skipped", 0),
                **info,
            )
            await asyncio.sleep(30 if self._producer_resumed.is_set() or state != "run" else 5)


async def _engine_versions(urls: list[str]) -> list[str | None]:
    import httpx

    async def one(client, url):
        for endpoint in ("/model_info", "/get_weight_version"):
            try:
                r = await client.get(url.rstrip("/") + endpoint)
            except httpx.HTTPError:
                return None
            if r.status_code == 200:
                return str(r.json().get("weight_version"))
        return None

    async with httpx.AsyncClient(timeout=10) as client:
        return list(await asyncio.gather(*(one(client, u) for u in urls)))


# =========================================================== trainer side


class PoolConsumerBuffer(DurableDataBuffer):
    """The trainer's buffer: groups come from the pool store's groups/ directory, written by the cells."""

    def __init__(self, input: DataBufferConstructorInput):
        DefaultDataBuffer.__init__(self, input)
        args = input.args
        self._pool = _store()
        self._ckpt_dir = getattr(args, "save", None) or getattr(args, "load", None)
        self._dir = self._pool.root
        self._max_carried_staleness = int(os.environ.get("MILES_DURABLE_MAX_STALENESS", "4"))
        K = _latest_iteration(self._ckpt_dir)
        self._loaded_iteration = K
        self._start_rollout_id = (K + 1) if K is not None else 0
        base = pool_publish_base(self._pool)
        self._base = base
        self._offset = 0
        self._rollout_offset = self._start_rollout_id - 1 - base
        self._first_new = base + 1
        self._valid = self._pool.lineage(K)
        # A restart adds publishes that are not training steps (the dead job's lost pushes, this job's re-push of
        # its checkpoint), so carried groups are renumbered to the version this job gives the same weights: the
        # push carrying the weights after step r is base + 1 + r - start_iter. Lags then count steps again.
        step_of = {0: -1, **{h["publish"]: h["rollout_id"] for h in self._pool.history() if h["publish"] <= base}}
        s0 = K if K is not None else -1
        self._remap = lambda v: v if v > base else max(base + 1 + step_of.get(v, -1) - s0, 0)
        self._pruned_through = K
        self._gid_of: dict[int, str] = {}
        self._carried_global_oldest: dict[int, int] = {}
        self._seen: set[str] = set()
        self._metric_written = self._metric_write_bytes = 0
        self._metric_write_s = 0.0
        self._metric_carried_dropped_stale = self._metric_claim_misses = 0
        self._metric_ingested = self._metric_lost_branch = 0
        self._poll_s = float(os.environ.get("POOL_POLL_S", "5"))
        self._reload_stats = {}
        self._return_lost_steps()
        logger.info(
            "pool consumer %s: iteration %s, publish base %s, lineage %s",
            self._dir, K, base, sorted(self._valid),
        )

    def _return_lost_steps(self) -> None:
        stats = {"returned_lost_steps": 0, "pruned_consumed_dirs": 0}
        root = self._p("consumed")
        for name in sorted(os.listdir(root)):
            if not name.isdigit():
                continue
            src = os.path.join(root, name)
            if self._loaded_iteration is not None and int(name) <= self._loaded_iteration:
                shutil.rmtree(src, ignore_errors=True)
                stats["pruned_consumed_dirs"] += 1
                continue
            for fname in os.listdir(src):
                if fname.endswith(".pt") and self._move(fname, os.path.join("consumed", name), "groups"):
                    stats["returned_lost_steps"] += 1
            shutil.rmtree(src, ignore_errors=True)
        self._reload_stats = stats

    def _scan(self) -> list[tuple[float, str, DataBufferInput | None, dict]]:
        """Load up to the free capacity of new groups from disk, oldest first; drop lost-branch ones."""
        free = self._capacity - len(self._buffer)
        if free <= 0:
            return []
        names = sorted(n for n in os.listdir(self._p("groups")) if n.endswith(".pt") and n[:-3] not in self._seen)
        out = []
        for fname in names:
            if len(out) >= free:
                break
            try:
                payload = torch.load(self._p("groups", fname), weights_only=False)
            except (FileNotFoundError, EOFError, RuntimeError):
                continue
            gid = payload["gid"]
            self._seen.add(gid)
            versions = payload.get("global_versions") or []
            if any(v < self._first_new and v not in self._valid for v in versions):
                self._move(fname, "groups", os.path.join("dropped", "lost_branch"))
                self._metric_lost_branch += 1
                continue
            if payload.get("global_oldest") is not None:
                payload["global_oldest"] = self._remap(payload["global_oldest"])
            out.append((payload["t_done"], gid, load_group(payload, 0, self._remap), payload))
        out.sort(key=lambda x: x[0])
        return out

    async def ingest_once(self) -> int:
        new = await asyncio.to_thread(self._scan)
        if not new:
            return 0
        async with self._cond:
            for _, gid, entry, payload in new:
                self._gid_of[id(entry)] = gid
                if payload.get("global_oldest") is not None:
                    self._carried_global_oldest[id(entry)] = payload["global_oldest"]
                self._buffer.append(entry)
            self._cond.notify_all()
        self._metric_ingested += len(new)
        return len(new)

    async def poll_loop(self) -> None:
        while True:
            await self.ingest_once()
            await asyncio.to_thread(self._pool.heartbeat_trainer, job=os.environ.get("SLURM_JOB_ID", ""), start_iter=self._loaded_iteration)
            await asyncio.sleep(self._poll_s)

    async def get(self, current_version: int | None = None, **context) -> DataBufferInput:
        if current_version is not None and not self._base < int(current_version) <= self._pool.current_publish():
            raise RuntimeError(
                f"driver weight version {current_version} is not a publish of this job (base {self._base}, "
                f"store at {self._pool.current_publish()}); launch the trainer with train_pool.py"
            )
        return await super().get(current_version=current_version, **context)

    async def put(self, input: DataBufferInput) -> None:
        raise RuntimeError("the pool trainer does not generate; groups come from the cells")

    def get_metrics(self, trainer_model_id: str | None = None) -> dict[str, float]:
        metrics = super().get_metrics(trainer_model_id)
        metrics["rollout/pool/ingested_groups"] = self._metric_ingested
        metrics["rollout/pool/dropped_lost_branch"] = self._metric_lost_branch
        metrics["rollout/pool/ready_on_disk"] = self._pool.ready_groups()
        self._metric_ingested = self._metric_lost_branch = 0
        return metrics


class PoolConsumerRolloutFn(FullyAsyncRolloutFn):
    """Trains from the pool store; the in-process producer never starts. The poll loop stands in for the worker,
    so a failing poller fails the step the same way a dead producer does."""

    async def __call__(self, input):
        if input.evaluation:
            return await super().__call__(input)
        if self._worker is None:
            self._output = PoolConsumerBuffer(
                DataBufferConstructorInput(args=self.args, unused_handler_fn=lambda prompt_group: None)
            )
            self._worker = asyncio.create_task(self._output.poll_loop())
            logger.info("pool consumer started")
        return await self._drain(input)
