from typing import Literal

from miles.utils.pydantic_utils import FrozenStrictBaseModel


class InferaRouterConfig(FrozenStrictBaseModel):
    host: str
    port: int
    # kv-aware needs each engine to publish KV events, which Miles-launched engines do not
    policy: Literal["round-robin"]
    # "both" pins a session's mixed picks too, so every turn of an agent session lands on one engine
    session_affinity: Literal["off", "prefill", "both"]
    session_affinity_ttl_seconds: int
    request_max_retries: int


def compute_infera_router_config(args, *, host: str, port: int) -> InferaRouterConfig:
    return InferaRouterConfig(
        host=host,
        port=port,
        policy=args.infera_router_policy,
        session_affinity=args.infera_session_affinity,
        session_affinity_ttl_seconds=args.infera_session_affinity_ttl_seconds,
        request_max_retries=args.infera_request_max_retries,
    )
