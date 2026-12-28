"""Engine-side RPCs for a weight-update session.

The session frame is: pause -> begin -> (transfer) -> set version -> end ->
resume. Callers gate driver-only calls (typically global rank 0) themselves.
"""

import dataclasses
import logging
import time
from argparse import Namespace
from collections.abc import Mapping, Sequence

from miles.backends.sglang_utils.sglang_api_client import SGLangApiClient
from miles.backends.training_utils.weight_update.rollout_cell_updater import _RolloutCellUpdater
from miles.utils import async_utils
from miles.utils.arguments import driver_owns_generation_pause
from miles.utils.http_utils import GeneralHttpClientProvider

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class PdPauseTarget:
    """What a weight sync over prefill/decode engines pauses: which cells prefill, and the router (if it can
    hold new calls) in front of them."""

    prefill_cell_ids: frozenset[str]
    router_url: str | None


def maybe_pause_engines(
    args: Namespace, cell_updaters: Sequence[_RolloutCellUpdater], pd: PdPauseTarget | None = None
) -> dict[str, float]:
    """Quiesce the engines for a weight write. Returns metrics of the pause.

    in_place pausing freezes requests and resumes them against their existing
    KV cache, so flushing would discard exactly what that mode preserves.
    """
    if driver_owns_generation_pause(args):
        return {}
    if pd is not None:
        return _pause_pd_engines(args, cell_updaters, pd)
    mode = args.pause_generation_mode
    async_utils.wait_futures([updater.submit_client_call("pause_generation", mode=mode) for updater in cell_updaters])
    if mode != "in_place":
        async_utils.wait_futures([updater.submit_client_call("flush_cache") for updater in cell_updaters])
    return {}


def maybe_resume_engines(
    args: Namespace, cell_updaters: Sequence[_RolloutCellUpdater], pd: PdPauseTarget | None = None
) -> dict[str, float]:
    if driver_owns_generation_pause(args):
        return {}
    async_utils.wait_futures([updater.submit_client_call("continue_generation") for updater in cell_updaters])
    if pd is None or pd.router_url is None:
        return {}
    released = _router_call(pd.router_url, "POST", "pd/release")
    if released is None:
        return {}
    logger.info(f"[pd-pause] router released new calls: {released}")
    metrics = {
        "held_s": released.get("held_s"),
        "released_waiting": released.get("released_waiting"),
        "finished_during_hold": released.get("finished_during_hold"),
        "still_in_flight_at_release": released.get("still_in_flight"),
        "drain_p50_s": (released.get("drain") or {}).get("p50_s"),
        "drain_max_s": (released.get("drain") or {}).get("max_s"),
    }
    return {f"pd_pause/{k}": float(v) for k, v in metrics.items() if v is not None}


def _pause_pd_engines(
    args: Namespace, cell_updaters: Sequence[_RolloutCellUpdater], pd: PdPauseTarget
) -> dict[str, float]:
    """Hold new calls at the router, let the prefill engines hand every call to its decode engine and flush
    their prefix caches, then pause every engine in place.

    A prefill engine is never paused with calls in it: SGLang counts calls waiting on a KV transfer as busy, so
    its cache could not be flushed, and a paused decode engine stops taking the transfers those calls wait on.
    In the drain mode, every call in flight finishes on the old weights first. Nothing is aborted.
    """
    started = time.monotonic()
    metrics: dict[str, float] = {}
    held = _router_call(pd.router_url, "POST", "pd/hold") if pd.router_url is not None else None
    if held is not None:
        metrics["pd_pause/in_flight_at_hold"] = float(held["in_flight"])
    else:
        logger.warning("[pd-pause] no router holds new calls during this weight sync")

    if args.pd_pause_mode == "drain" and held is not None:
        drained = _wait_router_drained(pd.router_url, timeout=args.pd_drain_timeout)
        metrics["pd_pause/drain_wait_s"] = time.monotonic() - started
        metrics["pd_pause/drained"] = float(drained)
        if not drained:
            logger.warning(
                f"[pd-pause] calls still in flight after {args.pd_drain_timeout}s: "
                "the decode engines keep them in place over the update"
            )

    prefill = [u for u in cell_updaters if u.cell_id in pd.prefill_cell_ids]
    flush_started = time.monotonic()
    # bounded by the per-request timeout of the cell updater, after which the cell is given up
    attempts = max(60, int(args.update_weight_engine_request_timeout) - 10)
    async_utils.wait_futures([u.submit_client_call("flush_cache", attempts=attempts) for u in prefill])
    metrics["pd_pause/prefill_flush_s"] = time.monotonic() - flush_started

    async_utils.wait_futures([u.submit_client_call("pause_generation", mode="in_place") for u in cell_updaters])
    metrics["pd_pause/pause_s"] = time.monotonic() - started
    logger.info(f"[pd-pause] engines paused ({args.pd_pause_mode}): {metrics}")
    return metrics


def _wait_router_drained(router_url: str, *, timeout: float, poll_interval: float = 0.2) -> bool:
    deadline = time.monotonic() + timeout
    while True:
        state = _router_call(router_url, "GET", "pd/gate")
        if state is not None and state["in_flight"] == 0:
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(poll_interval)


def _router_call(router_url: str, method: str, path: str) -> dict | None:
    """A gate call to the router. A router that cannot be reached holds nothing: the sync goes on without it."""

    async def call():
        client = GeneralHttpClientProvider.no_keepalive_client()
        response = await client.request(method, f"{router_url}/{path}", timeout=30.0)
        response.raise_for_status()
        return response.json()

    try:
        return async_utils.run(call())
    except Exception as error:
        logger.error(f"[pd-pause] {method} {router_url}/{path} failed: {error!r}")
        return None


def weight_update_selector(*, speculative_algorithm: str | None, enable_mtp_training: bool) -> str:
    """Engine runners a weight sync covers. A speculative draft is synced only when the
    trainer trains its MTP layers (--enable-mtp-training); any other draft keeps its startup weights."""
    if speculative_algorithm and not enable_mtp_training:
        return "target"
    return "all"


def begin_weight_update(
    cell_updaters: Sequence[_RolloutCellUpdater], selector: str = "all", *, sync_base: bool = True
) -> None:
    """Open a weight-update session on the selected engines. ``sync_base=False``
    declares an adapter-only session: no quant unpack, base tensors rejected."""
    async_utils.wait_futures(
        [
            updater.submit_client_call("begin_weight_update", selector=selector, sync_base=sync_base)
            for updater in cell_updaters
        ]
    )


def end_weight_update(
    cell_updaters: Sequence[_RolloutCellUpdater], *, expected_lora_checksums: Mapping | None = None
) -> None:
    """Close the session: re-finalize base weights (sync_base sessions) and apply
    the streamed LoRA stash (optionally verified against a sha256 manifest)."""
    results = async_utils.wait_futures(
        [
            updater.submit_client_call("end_weight_update", expected_lora_checksums=expected_lora_checksums)
            for updater in cell_updaters
        ]
    )
    for updater, result in zip(cell_updaters, results, strict=True):
        if isinstance(result, Mapping) and result.get("success") is False:
            updater.mark_errored(
                RuntimeError(f"end_weight_update failed on a rollout engine: {result.get('message')}")
            )


def register_lora_adapter(
    rollout_engines: Sequence[SGLangApiClient], *, lora_name: str, lora_config: Mapping, pinned: bool = False
) -> None:
    """Create-or-refresh an adapter's identity and config on every engine
    (weights zeroed; the bytes follow in the update stream)."""
    futures = [
        async_utils.submit(
            client.register_lora_adapter(lora_name=lora_name, config_dict=dict(lora_config), pinned=pinned)
        )
        for client in rollout_engines
    ]
    check_weight_sync_results(async_utils.wait_futures(futures), is_lora=True)


def set_weight_version(cell_updaters: Sequence[_RolloutCellUpdater], weight_version: int) -> None:
    async_utils.wait_futures(
        [
            updater.submit_client_call("update_weight_version", weight_version=str(weight_version))
            for updater in cell_updaters
        ]
    )


def check_weight_sync_results(results: list, *, is_lora: bool) -> None:
    """Raise if any engine reported a failed weight-sync RPC."""
    sync_type = "LoRA" if is_lora else "Base model"
    for result in results:
        if isinstance(result, Mapping):
            success = result.get("success")
            error_msg = result.get("error_message") or result.get("error") or "unknown error"
        elif hasattr(
            result, "success"
        ):  # config-access-exempt: weight-update transports return different result schemas
            success = result.success
            error_msg = getattr(
                result, "error_message", "unknown error"
            )  # config-access-exempt: weight-update transports return different result schemas
        else:
            continue

        if success is False:
            raise RuntimeError(
                f"{sync_type} weight sync failed on rollout engine: {error_msg}. "
                f"Check SGLang version compatibility."
            )
