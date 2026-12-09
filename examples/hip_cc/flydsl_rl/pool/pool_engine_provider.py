"""The pool trainer's inference engine provider: engines are whatever the cells have registered in the pool store.

    --custom-inference-engine-provider-path flydsl_rl.pool.pool_engine_provider.pool_engine_provider

Unlike the static external provider, the set changes while the trainer runs: a poll task reconciles a new engine as
a new cell and a departed engine (cell heartbeat stale, or state gone/stale) as ``None``, so the controller drops it
and reconnects weight transfer. Cell ids are never reused: an engine that comes back on the same host gets a new id.

Environment: ``POOL_ROOT``; ``POOL_MIN_ENGINES`` (init waits for this many live engines, default 1);
``POOL_ENGINE_POLL_S`` (default 15).
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Any

from miles.ray.rollout.external_engine_provider import (
    _EXTERNAL_MODEL_ID,
    _compute_engine_addrs,
    _discover_external_engine,
    _normalize_external_engine_url,
)
from miles.utils.workers.backend_capability.base import BackendCapability
from miles.utils.workers.naming import compute_cell_id, compute_worker_name
from miles.utils.workers.worker_info import WorkerInfo
from miles.utils.workers.worker_provider.base import BaseWorkerProvider, CellInfo, CellReconcileFn, StopWatchFn
from miles.utils.workers.worker_spec import NamedHostAndPorts

from flydsl_rl.pool.store import PoolStore

logger = logging.getLogger(__name__)

POOL_ID = "pool-inference-engine"


def pool_engine_provider(args: Any, *, capability: BackendCapability) -> "PoolEngineProvider":
    return PoolEngineProvider(args=args, store=PoolStore(os.environ["POOL_ROOT"]))


def live_engine_urls(store: PoolStore) -> dict[str, dict]:
    """url -> registry record, for engines that are ready on a live cell."""
    out = {}
    for rec in store.engines(live_only=True):
        if rec.get("state", "ready") == "ready" and rec.get("url"):
            out[_normalize_external_engine_url(rec["url"])] = rec
    return out


class PoolEngineProvider(BaseWorkerProvider):
    def __init__(self, *, args: Any, store: PoolStore, discover=_discover_external_engine) -> None:
        self._args = args
        self._store = store
        self._discover = discover
        self._next_index = 0
        self._cells: dict[str, tuple[CellInfo, NamedHostAndPorts]] = {}
        self._cell_of_url: dict[str, str] = {}
        self._cell_of_worker: dict[str, str] = {}
        self._poll_s = float(os.environ.get("POOL_ENGINE_POLL_S", "15"))

    async def init(self) -> None:
        need = int(os.environ.get("POOL_MIN_ENGINES", "1"))
        while True:
            live = await asyncio.to_thread(live_engine_urls, self._store)
            if len(live) >= need:
                break
            logger.info("pool engine provider: %d live engines, waiting for %d", len(live), need)
            await asyncio.sleep(self._poll_s)
        await self._sync(live, reconcile=None)

    async def _add(self, url: str) -> str:
        engine = await self._discover(url, api_key=getattr(self._args, "sglang_api_key", None))
        index = self._next_index
        self._next_index += 1
        cell_id = compute_cell_id(pool_id=POOL_ID, cell_index=index)
        worker_name = compute_worker_name(pool_id=POOL_ID, cell_index=index)
        info = CellInfo(
            cell_id=cell_id,
            pool_id=POOL_ID,
            alive=True,
            worker_names=[worker_name],
            workers_hash=url,
            meta=dict(
                model_id=_EXTERNAL_MODEL_ID,
                worker_type=engine.worker_type,
                num_gpus_per_engine=engine.num_gpus,
                gpu_offset=index * engine.num_gpus,
                sglang_api_key=getattr(self._args, "sglang_api_key", None),
                needs_offload=False,
                update_weights=True,
            ),
        )
        self._cells[cell_id] = (info, _compute_engine_addrs(engine))
        self._cell_of_url[url] = cell_id
        self._cell_of_worker[worker_name] = cell_id
        return cell_id

    def _remove(self, url: str) -> str:
        cell_id = self._cell_of_url.pop(url)
        info, _ = self._cells.pop(cell_id)
        for w in info.worker_names:
            self._cell_of_worker.pop(w, None)
        return cell_id

    async def _sync(self, live: dict[str, dict], reconcile: CellReconcileFn | None) -> None:
        for url in sorted(set(self._cell_of_url) - set(live)):
            cell_id = self._remove(url)
            logger.info("pool engine provider: engine %s left (%s)", url, cell_id)
            if reconcile is not None:
                await reconcile(cell_id, None)
        for url in sorted(set(live) - set(self._cell_of_url)):
            try:
                cell_id = await self._add(url)
            except (TimeoutError, OSError) as e:
                logger.warning("pool engine provider: engine %s registered but unreachable: %s", url, e)
                continue
            logger.info("pool engine provider: engine %s joined as %s", url, cell_id)
            if reconcile is not None:
                await reconcile(cell_id, self._cells[cell_id][0])

    async def watch_cells(self, reconcile: CellReconcileFn) -> StopWatchFn:
        for cell_id, (info, _) in list(self._cells.items()):
            await reconcile(cell_id, info)

        async def poll() -> None:
            while True:
                await asyncio.sleep(self._poll_s)
                try:
                    live = await asyncio.to_thread(live_engine_urls, self._store)
                    await self._sync(live, reconcile)
                except Exception:
                    logger.exception("pool engine provider: poll failed; retrying")

        task = asyncio.create_task(poll())

        async def stop() -> None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

        return stop

    async def get_addrs(self, worker_name: str) -> NamedHostAndPorts:
        return self._cells[self._cell_of_worker[worker_name]][1]

    def get_worker_infos(self, *, cell_ids: list[str]) -> list[list[WorkerInfo]]:
        return [
            [
                WorkerInfo(name=w, generation=0, self_addrs=self._cells[cid][1], gpu_ids=[])
                for w in self._cells[cid][0].worker_names
            ]
            for cid in cell_ids
        ]

    def expected_num_cells(self, *, group_id: str) -> int:
        return sum(1 for info, _ in self._cells.values() if info.meta["model_id"] == group_id)
