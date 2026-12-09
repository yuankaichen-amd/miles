"""Trainer entry point for the persistent rollout pool: miles' train_async with every weight push recorded in the
pool store first.

The store's publish counter P is the weight version the engines report. Recording P (with the step whose weights it
carries) before the push means a counter is never reused for different weights, even if this job dies mid-push and a
new trainer job takes over the same engines. The updater starts at ``MILES_INITIAL_WEIGHT_VERSION``, which the
launcher sets to the pool's current publish, so the version the push returns equals P; the consumer buffer
refuses a driver version the store has not recorded.

Run exactly like train_async.py, with ``POOL_ROOT`` and ``MILES_INITIAL_WEIGHT_VERSION`` set.
"""

from __future__ import annotations

import asyncio
import logging
import os

import train_async
from flydsl_rl.pool.store import PoolStore
from miles.utils.arguments import parse_args
from miles.utils.async_utils import with_disposer

logger = logging.getLogger(__name__)


def install(args) -> PoolStore:
    store = PoolStore(os.environ["POOL_ROOT"])
    base = int(os.environ["MILES_INITIAL_WEIGHT_VERSION"])
    if base != store.current_publish():
        raise RuntimeError(f"MILES_INITIAL_WEIGHT_VERSION={base} but the pool's current publish is {store.current_publish()}")
    job = os.environ.get("SLURM_JOB_ID") or f"pid{os.getpid()}"
    start_iter = args.start_rollout_id - 1 if args.start_rollout_id > 0 else None
    push = train_async.update_weights

    async def recorded_push(args, actor_model, rollout_executor, inference_controller, *, rollout_id=None, **kw):
        publish = store.current_publish() + 1
        # the job's first push re-publishes what it loaded: the checkpoint start_iter, or the base weights
        step = rollout_id if rollout_id is not None else (start_iter if start_iter is not None else -1)
        await asyncio.to_thread(store.commit_publish, publish, step, job, start_iter)
        logger.info("pool publish %d: weights after step %d (job %s)", publish, step, job)
        await push(args, actor_model, rollout_executor, inference_controller, rollout_id=rollout_id, **kw)

    train_async.update_weights = recorded_push
    return store


if __name__ == "__main__":
    args = parse_args()
    install(args)
    asyncio.run(with_disposer(train_async.train, args))
