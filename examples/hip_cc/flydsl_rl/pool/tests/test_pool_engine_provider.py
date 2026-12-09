"""Offline test for flydsl_rl.pool.pool_engine_provider (CPU only; inside the miles image).

python3 flydsl_rl/pool/tests/test_pool_engine_provider.py
"""

import asyncio
import os
import sys
import tempfile
import time
from argparse import Namespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "..")))

from flydsl_rl.pool.pool_engine_provider import PoolEngineProvider  # noqa: E402
from flydsl_rl.pool.store import PoolStore  # noqa: E402
from miles.ray.rollout.external_engine_provider import _ExternalEngineInfo, _parse_external_engine_url  # noqa: E402


async def fake_discover(url, *, api_key):
    a = _parse_external_engine_url(url)
    return _ExternalEngineInfo(url=url, host=a.host, port=a.port, worker_type="regular", num_gpus=8,
                               disaggregation_bootstrap_port=None)


def test_join_leave_rejoin():
    root = tempfile.mkdtemp()
    os.environ.update(POOL_ENGINE_POLL_S="0.2", POOL_MIN_ENGINES="2")
    s = PoolStore(root, stale_s=60)
    s.heartbeat_cell("a", state="run")
    s.register_engine("a", "h1", url="http://10.0.0.1:30000", state="ready")
    prov = PoolEngineProvider(args=Namespace(sglang_api_key=None), store=s, discover=fake_discover)
    events = []

    async def reconcile(cell_id, info):
        events.append((cell_id, None if info is None else info.workers_hash))

    async def scenario():
        init = asyncio.create_task(prov.init())
        await asyncio.sleep(0.5)
        assert not init.done(), "init waits for POOL_MIN_ENGINES live engines"
        s.heartbeat_cell("b", state="run")
        s.register_engine("b", "h2", url="10.0.0.2:30000", state="ready")
        await asyncio.wait_for(init, 5)
        stop = await prov.watch_cells(reconcile)
        assert sorted(h for _, h in events) == ["http://10.0.0.1:30000", "http://10.0.0.2:30000"]
        first_ids = {c for c, _ in events}

        s.heartbeat_cell("b", state="gone")  # cell b leaves
        await asyncio.sleep(0.6)
        assert events[-1][1] is None and events[-1][0] in first_ids
        assert prov.expected_num_cells(group_id="default") == 1

        s.heartbeat_cell("b", state="run")  # b's successor comes back on the same host
        s.register_engine("b", "h2", url="http://10.0.0.2:30000", state="ready")
        await asyncio.sleep(0.6)
        cid, url = events[-1]
        assert url == "http://10.0.0.2:30000" and cid not in first_ids, "a returning engine gets a new cell id"

        s.set_engine_state("a", "h1", state="stale")  # an engine that missed a push is dropped until it re-pulls
        await asyncio.sleep(0.6)
        assert events[-1][1] is None
        addrs = await prov.get_addrs(prov.get_worker_infos(cell_ids=[cid])[0][0].name)
        assert addrs["primary"].port == 30000
        await stop()

    asyncio.new_event_loop().run_until_complete(scenario())


if __name__ == "__main__":
    t0 = time.time()
    test_join_leave_rejoin()
    print(f"PASS test_join_leave_rejoin {time.time() - t0:.2f}s\n1/1 passed")
