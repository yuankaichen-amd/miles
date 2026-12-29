import argparse
from typing import Any, ClassVar

from sglang_router.launch_router import RouterArgs

from miles.router.backend import RouterKind
from miles.router.dynamo.config import DynamoConfig
from miles.utils.args.schema import A, Arg, BaseConfig

_ROUTER_DEST_PREFIX = "router_"


# TODO: use all sglang router arguments with `--sglang-router` prefix
class RouterConfig(BaseConfig):
    _mutable_fields: ClassVar[frozenset[str]] = frozenset(
        {"sglang_model_routers", "sglang_router_ip", "sglang_router_port"}
    )

    sglang_model_routers: dict[str, tuple[str, int]] | None
    sglang_router_ip: A[str | None, Arg(help="IP address of the SGLang router")] = None
    sglang_router_port: A[int | None, Arg(help="Port of the SGLang router")] = None
    sglang_router_policy: A[
        str | None,
        Arg(help="Routing policy for the SGLang router (e.g., 'consistent_hashing', 'round_robin')"),
    ] = None
    sglang_router_request_timeout_secs: A[
        int,
        Arg(help="Timeout for requests to the SGLang router in seconds"),
    ] = 14400

    router_args: dict[str, Any]

    dynamo_config: A[
        DynamoConfig | None,
        Arg(type_parser=str, help="Dynamo router/sidecar JSON configuration."),
    ] = None

    router: A[
        RouterKind,
        Arg(
            choices=list(RouterKind),
            type_parser=RouterKind,
            help="The router in front of each model's inference engines: sgl-router, Miles, or Infera "
            "(AMD's router; needs the Infera package importable, e.g. on PYTHONPATH).",
        ),
    ] = RouterKind.SGLANG
    miles_router_timeout: A[float | None, Arg(help="Timeout for MilesRouter HTTP requests in seconds.")] = None
    miles_router_max_connections: A[
        int | None,
        Arg(help="Max connections for MilesRouter HTTP client. When unset, the HTTP client has no connection cap."),
    ] = None
    infera_router_policy: A[
        str,
        Arg(choices=["round-robin"], help="Infera routing policy (--router infera)."),
    ] = "round-robin"
    infera_session_affinity: A[
        str,
        Arg(
            choices=["off", "prefill", "both"],
            help="Infera session affinity (--router infera): keep a session's requests on the engine it used last.",
        ),
    ] = "both"
    infera_session_affinity_ttl_seconds: A[
        int, Arg(help="Idle seconds before Infera drops a session's engine binding (--router infera).")
    ] = 3600
    infera_num_routers: A[
        int,
        Arg(
            help="Infera router processes per model, on consecutive ports (--router infera). Session server i talks "
            "to router i mod N, which keeps a session on one router; engines register with every router and a PD "
            "weight sync holds and releases all of them. One router process tops out at about 25 req/s with R3.",
        ),
    ] = 1
    infera_request_max_retries: A[
        int,
        Arg(help="Other engines Infera tries when a request fails before its first byte (--router infera)."),
    ] = 1
    miles_router_health_check_failure_threshold: A[
        int,
        Arg(help="Number of consecutive failures before marking a worker as unhealthy."),
    ] = 3

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        super().add_arguments(parser=parser)
        parser.add_argument(
            "--use-miles-router",
            dest="router",
            action="store_const",
            const=RouterKind.MILES,
            help="Alias for --router miles.",
        )
        RouterArgs.add_cli_args(parser, use_router_prefix=True, exclude_host_port=True)

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> dict[str, Any]:
        parser = _make_prefixed_cli_parser()
        values = vars(args)
        return {
            "router_args": {
                action.dest.removeprefix(_ROUTER_DEST_PREFIX): values[action.dest] for action in parser._actions
            }
        }

    @classmethod
    def arg_names(cls) -> set[str]:
        return {action.dest for action in _make_prefixed_cli_parser()._actions}


def _make_prefixed_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False)
    RouterArgs.add_cli_args(parser, use_router_prefix=True, exclude_host_port=True)
    return parser
