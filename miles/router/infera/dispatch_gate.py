"""Hold new inference calls at the router while a PD weight sync runs.

With prefill and decode on separate engines, pausing the engines alone cannot quiesce them: a paused decode
engine stops receiving the KV its prefill engine is sending, and a prefill engine keeps admitting calls whose
decode leg is paused. The trainer instead closes this gate (POST /pd/hold), lets the engines settle, updates
them, resumes them and opens the gate again (POST /pd/release). Calls that arrive in between wait here and are
dispatched once the gate opens; none is aborted.

The gate also times every call that was in flight when it closed, which is the drain the trainer waits for in
the drain pause mode and the span over the update in the in_place mode.
"""

import asyncio
import dataclasses
import logging
import statistics
import time

logger = logging.getLogger(__name__)

GATED_PATHS = frozenset({"/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/responses", "/generate"})


@dataclasses.dataclass
class _Hold:
    started: float
    pending: set[int]
    in_flight_at_hold: int
    finish_offsets_s: list[float] = dataclasses.field(default_factory=list)
    released: float | None = None
    released_waiting: int = 0


def _summary(offsets: list[float]) -> dict[str, float | None]:
    if not offsets:
        return {"p50_s": None, "max_s": None}
    return {"p50_s": round(statistics.median(offsets), 3), "max_s": round(max(offsets), 3)}


class DispatchGate:
    """ASGI middleware around the router app."""

    def __init__(self, app, *, clock=time.monotonic) -> None:
        self.app = app
        self._clock = clock
        self._open = asyncio.Event()
        self._open.set()
        self._next_call_id = 0
        self._in_flight: set[int] = set()
        self._waiting = 0
        self._hold: _Hold | None = None
        # Holds already released whose calls are still running (in_place keeps them going over the update).
        self._spanning: list[_Hold] = []

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http" or scope["method"] != "POST" or scope["path"] not in GATED_PATHS:
            await self.app(scope, receive, send)
            return
        if not self._open.is_set():
            self._waiting += 1
            try:
                while not self._open.is_set():
                    await self._open.wait()
            finally:
                self._waiting -= 1
        call_id = self._next_call_id
        self._next_call_id += 1
        self._in_flight.add(call_id)
        try:
            await self.app(scope, receive, send)
        finally:
            self._finish(call_id)

    def _finish(self, call_id: int) -> None:
        self._in_flight.discard(call_id)
        now = self._clock()
        for hold in [self._hold, *self._spanning]:
            if hold is not None and call_id in hold.pending:
                hold.pending.discard(call_id)
                hold.finish_offsets_s.append(now - hold.started)
        for hold in [h for h in self._spanning if not h.pending]:
            self._spanning.remove(hold)
            logger.info(f"[pd-gate] calls in flight at the hold all finished: {self._hold_record(hold)}")

    def hold(self) -> dict:
        if self._hold is None:
            self._open.clear()
            self._hold = _Hold(
                started=self._clock(), pending=set(self._in_flight), in_flight_at_hold=len(self._in_flight)
            )
            logger.info(f"[pd-gate] holding new calls; {len(self._in_flight)} in flight")
        return self.state()

    def release(self) -> dict:
        hold = self._hold
        if hold is None:
            return {"held": False}
        hold.released = self._clock()
        hold.released_waiting = self._waiting
        self._hold = None
        self._open.set()
        if hold.pending:
            self._spanning.append(hold)
        record = self._hold_record(hold)
        logger.info(f"[pd-gate] released: {record}")
        return record

    def state(self) -> dict:
        hold = self._hold
        return {
            "held": hold is not None,
            "in_flight": len(self._in_flight),
            "waiting": self._waiting,
            "pending_from_hold": len(hold.pending) if hold is not None else 0,
            "held_s": round(self._clock() - hold.started, 3) if hold is not None else None,
        }

    def _hold_record(self, hold: _Hold) -> dict:
        end = hold.released if hold.released is not None else self._clock()
        finished_in_hold = [t for t in hold.finish_offsets_s if t <= end - hold.started]
        return {
            "held_s": round(end - hold.started, 3),
            "in_flight_at_hold": hold.in_flight_at_hold,
            "finished_during_hold": len(finished_in_hold),
            "drain": _summary(finished_in_hold),
            "still_in_flight": len(hold.pending),
            # once every call in flight at the hold has finished: their finish times, from the hold
            "all_finished": _summary(hold.finish_offsets_s) if not hold.pending else None,
            "released_waiting": hold.released_waiting,
        }
