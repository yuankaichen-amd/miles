"""Offline tests for the pool's publish recording and the cell weight gate (CPU only; run inside the miles image).

python3 flydsl_rl/pool/tests/test_train_pool.py
"""

import asyncio
import http.server
import json
import os
import sys
import tempfile
import threading
import time
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "..")))  # examples/hip_cc

import train_async  # noqa: E402

from flydsl_rl.pool import pool_buffer as pb  # noqa: E402
from flydsl_rl.pool import train_pool  # noqa: E402
from flydsl_rl.pool.store import PoolStore  # noqa: E402


def with_push_recorder(root, base, start_rollout_id):
    os.environ.update(POOL_ROOT=root, MILES_INITIAL_WEIGHT_VERSION=str(base), SLURM_JOB_ID=f"j{start_rollout_id}")
    seen = []

    async def fake_push(args, actor_model, rollout_executor, inference_controller, *, rollout_id=None):
        seen.append((rollout_id, PoolStore(root).current_publish()))

    train_async.update_weights = fake_push
    store = train_pool.install(SimpleNamespace(start_rollout_id=start_rollout_id))
    return store, seen


def test_publish_recorded_before_each_push():
    root = tempfile.mkdtemp()
    store, seen = with_push_recorder(root, 0, 0)
    for r in (None, 0, 1):
        asyncio.run(train_async.update_weights(None, None, None, None, rollout_id=r))
    assert seen == [(None, 1), (0, 2), (1, 3)], seen  # the record lands before the engines see the version
    assert [(h["publish"], h["rollout_id"], h["start_iter"]) for h in store.history()] == [(1, -1, None), (2, 0, None), (3, 1, None)]

    # job 1 checkpointed iteration 1 then died after pushing step 2; job 2 resumes from 1 on the same engines
    asyncio.run(train_async.update_weights(None, None, None, None, rollout_id=2))
    store, seen = with_push_recorder(root, 4, 2)
    asyncio.run(train_async.update_weights(None, None, None, None))
    asyncio.run(train_async.update_weights(None, None, None, None, rollout_id=2))
    assert [(h["publish"], h["rollout_id"], h["start_iter"]) for h in store.history()][-2:] == [(5, 1, 1), (6, 2, 1)]
    assert store.lineage(1) == {0, 1, 2, 3, 5} and store.lineage(2) == {0, 1, 2, 3, 5, 6}


def test_stale_base_refused():
    root = tempfile.mkdtemp()
    PoolStore(root).commit_publish(1, -1, "j0", None)
    try:
        with_push_recorder(root, 0, 0)
    except RuntimeError:
        return
    raise AssertionError("a trainer launched with an old base would reuse publish 1")


def test_engine_version_gate():
    version = {"v": "default"}

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps({"weight_version": version["v"]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        assert asyncio.run(pb._engine_versions([url])) == ["default"]
        version["v"] = "7"
        assert asyncio.run(pb._engine_versions([url])) == ["7"]
        assert asyncio.run(pb._engine_versions(["http://127.0.0.1:1"])) == [None]
    finally:
        srv.shutdown()


def test_fully_async_accepts_pool_rollout_fns():
    from miles.utils.arguments import FULLY_ASYNC_ROLLOUT_PATH, resolve_rollout_function_paths

    for path in ("flydsl_rl.pool.pool_buffer.PoolConsumerRolloutFn", "flydsl_rl.pool.pool_buffer.CellRolloutFn"):
        args = SimpleNamespace(fully_async=True, rollout_function_path=path, eval_function_path=None)
        assert resolve_rollout_function_paths(args) == (path, path)
    args = SimpleNamespace(fully_async=True, rollout_function_path=None, eval_function_path=None)
    assert resolve_rollout_function_paths(args)[0] == FULLY_ASYNC_ROLLOUT_PATH
    args = SimpleNamespace(fully_async=True, rollout_function_path="flydsl_rl.pool.store.PoolStore", eval_function_path=None)
    assert resolve_rollout_function_paths(args)[0] == FULLY_ASYNC_ROLLOUT_PATH


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t0 = time.time()
        t()
        print(f"PASS {t.__name__} {time.time() - t0:.2f}s", flush=True)
    print(f"{len(tests)}/{len(tests)} passed")
