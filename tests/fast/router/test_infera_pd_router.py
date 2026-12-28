import asyncio

import httpx
import pytest

pytest.importorskip("infera")

import miles.router.infera.router as router_module  # noqa: E402
from miles.router.infera.config import InferaRouterConfig  # noqa: E402

# Infera's init_app returns its module-level app, so routes added by a second build_app would never be reached: build
# the router once for the module.


@pytest.fixture(scope="module")
def router():
    pools = []
    original = router_module.StaticRegistry.__init__

    def recording_init(self, policy, breaker):
        original(self, policy, breaker)
        pools.append(self.pool)

    mp = pytest.MonkeyPatch()
    mp.setattr(router_module.StaticRegistry, "__init__", recording_init)
    try:
        gate = router_module.build_app(
            InferaRouterConfig(
                host="127.0.0.1",
                port=1,
                policy="round-robin",
                session_affinity="both",
                session_affinity_ttl_seconds=3600,
                request_max_retries=1,
            )
        )
    finally:
        mp.undo()
    [pool] = pools
    return gate, pool


def _call(gate, fn):
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=gate), base_url="http://router") as client:
            return await fn(client)

    return asyncio.run(run())


def test_prefill_and_decode_workers_register_for_sglang_bootstrap(router) -> None:
    """Infera's DisaggRouter pairs workers by these modes and puts the prefill bootstrap address in both legs."""
    from infera.common.worker_pool import DisaggMode
    from infera.router.disagg_protocols import resolve_protocol

    gate, pool = router

    async def body(client):
        r = await client.post("/workers", json={"url": "http://10.0.0.1:30000", "worker_type": "prefill"})
        assert r.status_code == 400
        for payload in (
            {"url": "http://10.0.0.1:30000", "worker_type": "prefill", "bootstrap_port": 11000},
            {"url": "http://10.0.0.2:30000", "worker_type": "decode"},
            {"url": "http://10.0.0.3:30000"},
        ):
            assert (await client.post("/workers", json=payload)).status_code == 200
        return (await client.get("/workers")).json()["workers"]

    workers = _call(gate, body)
    assert {w["url"]: w["worker_type"] for w in workers} == {
        "http://10.0.0.1:30000": "prefill",
        "http://10.0.0.2:30000": "decode",
        "http://10.0.0.3:30000": "regular",
    }
    [p] = pool.list_active(mode=DisaggMode.PREFILL)
    [d] = pool.list_active(mode=DisaggMode.DECODE)
    leg = resolve_protocol(p, d).annotate_prefill({}, p, d, room_id=7)
    assert (leg["bootstrap_host"], leg["bootstrap_port"], leg["bootstrap_room"]) == ("10.0.0.1", 11000, 7)


def test_gate_endpoints(router) -> None:
    gate, _ = router

    async def body(client):
        assert (await client.post("/pd/hold")).json()["held"] is True
        assert (await client.get("/pd/gate")).json()["in_flight"] == 0
        record = (await client.post("/pd/release")).json()
        assert record["in_flight_at_hold"] == 0 and record["released_waiting"] == 0
        assert (await client.get("/pd/gate")).json()["held"] is False

    _call(gate, body)
