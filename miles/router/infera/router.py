"""Infera (AMD's inference router) in front of Miles-launched SGLang engines.

Infera's own server discovers workers through etcd or Kubernetes and serves only the OpenAI endpoints. Here its
routing policy, circuit breaker and dispatch run in-process instead: Miles registers engines through the same
/workers API as sgl-router, and SGLang's native /generate (token ids, logprobs, routed experts) is dispatched like
the OpenAI paths. Weight updates go to the engines directly, as with every Miles router.

Prefill and decode engines register with their worker_type, and Infera's DisaggRouter then sends each call to a
prefill/decode pair over SGLang's bootstrap protocol. The dispatch gate (dispatch_gate.py) holds new calls while
a weight sync updates such a pair.
"""

import json
import logging
import sys
from urllib.parse import quote, urlsplit

import setproctitle
import uvicorn
from fastapi import Request
from fastapi.responses import JSONResponse

from miles.router.infera.config import InferaRouterConfig
from miles.router.infera.dispatch_gate import DispatchGate
from miles.utils.logging_utils import configure_logger_raw
from miles.utils.workers.argv_utils import parse_config_argv

logger = logging.getLogger(__name__)


class StaticRegistry:
    """The part of infera.common.discovery.Registry the app and routers read, fed by Miles instead of etcd."""

    def __init__(self, policy, breaker) -> None:
        from infera.common.worker_pool import WorkerPool

        class SingleModelPool(WorkerPool):
            # Every Miles engine serves the one policy model, whatever name a client puts in "model"; Infera's
            # filter would match it against the registered model_name and find no worker.
            def list_active(self, model=None, mode=None):
                return super().list_active(model=None, mode=mode)

        self.pool = SingleModelPool()
        self._policy = policy
        self._breaker = breaker

    def list_all(self):
        return self.pool.list_all()

    def add(self, url: str, worker_type: str = "regular", bootstrap_port: int | None = None) -> str:
        from infera.common.worker_pool import DisaggMode, EngineType, WorkerInfo

        worker_id = _worker_id(url)
        if self.pool.get(worker_id) is None:
            info = WorkerInfo(
                worker_id=worker_id,
                url=url,
                model_name="",
                engine=EngineType.SGLANG,
                disagg_mode=DisaggMode.MIXED if worker_type == "regular" else DisaggMode(worker_type),
                disagg_meta=_disagg_meta(url, worker_type, bootstrap_port),
            )
            self.pool.add(info)
            self._policy.on_worker_added(info)
            logger.info(f"[infera-router] Added {worker_type} worker {url}")
        return worker_id

    def remove(self, url: str) -> None:
        worker_id = _worker_id(url)
        if self.pool.get(worker_id) is not None:
            self.pool.remove(worker_id)
            self._policy.on_worker_removed(worker_id)
            self._breaker.forget(worker_id)
            logger.info(f"[infera-router] Removed worker {url}")


def build_app(config: InferaRouterConfig) -> DispatchGate:
    """The router app behind its dispatch gate (an ASGI app)."""
    import infera.router.disagg
    import infera.router.mixed
    from infera.router.auto import AutoRouter
    from infera.router.breaker import CircuitBreaker
    from infera.router.policy.factory import build_policy
    from infera.server import app as infera_app

    # Infera stamps SGLang bodies with priority and retention fields that only its own SGLang worker wrapper
    # strips; plain SGLang's /generate rejects the unknown field. Both routers import the function by name.
    infera.router.mixed.inject_engine_priority = lambda body, hints, engine: dict(body)
    infera.router.disagg.inject_engine_priority = lambda body, hints, engine: dict(body)

    policy = build_policy(
        config.policy,
        session_affinity=config.session_affinity,
        session_affinity_ttl_seconds=config.session_affinity_ttl_seconds,
    )
    breaker = CircuitBreaker()
    registry = StaticRegistry(policy, breaker)
    router = AutoRouter(registry.pool, policy, request_max_retries=config.request_max_retries, breaker=breaker)
    app = infera_app.init_app(registry, router, kv=policy.kv_client)
    gate = DispatchGate(app)

    async def create_worker(request: Request):
        payload = json.loads(await request.body() or b"{}")
        url = payload.get("url")
        if not url:
            return JSONResponse(status_code=400, content={"error": "url is required in the JSON body"})
        worker_type = payload.get("worker_type", "regular")
        if worker_type not in ("regular", "prefill", "decode"):
            return JSONResponse(status_code=400, content={"error": f"unknown worker_type {worker_type!r}"})
        bootstrap_port = payload.get("bootstrap_port")
        if worker_type == "prefill" and not isinstance(bootstrap_port, int):
            return JSONResponse(status_code=400, content={"error": "a prefill worker needs an integer bootstrap_port"})
        return {"status": "success", "worker_id": registry.add(url, worker_type, bootstrap_port)}

    async def get_workers():
        return {
            "workers": [
                {"id": w.worker_id, "url": w.url, "worker_type": _worker_type(w.disagg_mode.value)}
                for w in registry.list_all()
            ]
        }

    async def delete_worker(worker_id: str):
        # the path is percent-decoded before routing, so the id arrives as the url itself
        registry.remove(worker_id)
        return {"status": "success"}

    async def generate(request: Request):
        return await infera_app._dispatch_inference(request, path="/generate")

    app.post("/workers")(create_worker)
    app.get("/workers")(get_workers)
    app.delete("/workers/{worker_id:path}")(delete_worker)
    app.post("/generate")(generate)
    app.post("/pd/hold")(gate.hold)
    app.get("/pd/gate")(gate.state)
    app.post("/pd/release")(gate.release)
    return gate


def run_router(config: InferaRouterConfig) -> None:
    configure_logger_raw("infera_router")
    setproctitle.setproctitle("miles-infera-router")
    logger.info(f"[infera-router] {config}")
    uvicorn.run(build_app(config), host=config.host, port=config.port, log_level="info")


def _worker_id(worker_url: str) -> str:
    # quoted so the id is one path segment of DELETE /workers/{id}
    return quote(worker_url, safe="")


def _worker_type(disagg_mode: str) -> str:
    return "regular" if disagg_mode == "mixed" else disagg_mode


def _disagg_meta(url: str, worker_type: str, bootstrap_port: int | None) -> dict:
    """SGLang's bootstrap protocol: the router puts the prefill engine's bootstrap address into both legs."""
    if worker_type == "regular":
        return {}
    params = {}
    if worker_type == "prefill":
        params["bootstrap_addr"] = f"{urlsplit(url).hostname}:{bootstrap_port}"
    return {"protocol": "sglang-bootstrap", "params": params}


if __name__ == "__main__":
    run_router(parse_config_argv(InferaRouterConfig, sys.argv[1:]))
