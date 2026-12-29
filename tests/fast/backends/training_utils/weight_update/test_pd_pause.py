from argparse import Namespace
from typing import Any

import pytest

from miles.backends.training_utils.weight_update import session
from miles.backends.training_utils.weight_update.rollout_cell_updater import create_rollout_cell_updaters
from miles.backends.training_utils.weight_update.session import (
    PdPauseTarget,
    maybe_pause_engines,
    maybe_resume_engines,
)

ROUTER = "http://router:1"


def _make_args(*, mode: str = "in_place", drain_timeout: float = 5.0) -> Namespace:
    return Namespace(
        ft_components=["weight_update"],
        update_weight_engine_request_timeout=10.0,
        fully_async=True,
        colocate=False,
        pause_generation_mode="retract",
        pd_pause_mode=mode,
        pd_drain_timeout=drain_timeout,
    )


class _Log:
    def __init__(self) -> None:
        self.events: list[tuple[str, ...]] = []


class _Client:
    def __init__(self, name: str, log: _Log) -> None:
        self._name = name
        self._log = log

    def __getattr__(self, method: str):
        async def call(**kwargs: Any) -> Any:
            self._log.events.append((self._name, method, *[f"{k}={v}" for k, v in sorted(kwargs.items())]))
            return {"success": True}

        return call


class _Router:
    """The routers' gate endpoints: each router has its own in-flight count per poll; None is a router that does
    not answer."""

    def __init__(self, log: _Log, in_flight: list[int], routers: tuple[str, ...] = (ROUTER,), down=()) -> None:
        self._log = log
        self._in_flight = in_flight
        self._routers = routers
        self._down = set(down)

    def __call__(self, router_urls, method: str, path: str) -> list[dict | None]:
        expected = self._routers if path != "pd/gate" else tuple(u for u in self._routers if u not in self._down)
        assert tuple(router_urls) == expected
        self._log.events.append(("router", path))
        if path == "pd/gate":
            in_flight = self._in_flight.pop(0) if len(self._in_flight) > 1 else 0
        else:
            in_flight = self._in_flight[0]
        return [None if url in self._down else self._answer(i, path, in_flight) for i, url in enumerate(router_urls)]

    @staticmethod
    def _answer(i: int, path: str, in_flight: int) -> dict:
        if path == "pd/hold":
            return {"held": True, "in_flight": in_flight}
        if path == "pd/gate":
            return {"held": True, "in_flight": in_flight}
        if path == "pd/release":
            return {
                "held_s": 3.5 + i,
                "released_waiting": 7,
                "finished_during_hold": 2,
                "still_in_flight": 1,
                "drain": {"p50_s": 1.0 + i, "max_s": 4.0 + i},
            }
        raise AssertionError(path)


def _setup(monkeypatch, in_flight: list[int], routers: tuple[str, ...] = (ROUTER,), down=()):
    log = _Log()
    monkeypatch.setattr(session, "_router_calls", _Router(log, in_flight, routers, down))
    monkeypatch.setattr(session.time, "sleep", lambda _: None)
    clients = [_Client("p0", log), _Client("d0", log), _Client("d1", log)]
    updaters = list(create_rollout_cell_updaters(_make_args(), clients, ["p0", "d0", "d1"]).values())
    return log, updaters, PdPauseTarget(prefill_cell_ids=frozenset({"p0"}), router_urls=routers)


class TestPdPause:
    def test_in_place_holds_calls_then_flushes_prefill_before_pausing(self, monkeypatch) -> None:
        """A prefill engine paused with calls in it can never flush; a decode engine paused first would strand
        the transfers those calls wait on."""
        log, updaters, target = _setup(monkeypatch, in_flight=[5])

        metrics = maybe_pause_engines(_make_args(), updaters, target)

        assert log.events[0] == ("router", "pd/hold")
        assert log.events[1] == ("p0", "flush_cache", "attempts=60")
        assert sorted(log.events[2:]) == [
            ("d0", "pause_generation", "mode=in_place"),
            ("d1", "pause_generation", "mode=in_place"),
            ("p0", "pause_generation", "mode=in_place"),
        ]
        assert metrics["pd_pause/in_flight_at_hold"] == 5.0
        assert "pd_pause/drain_wait_s" not in metrics

    def test_drain_waits_for_the_calls_in_flight_before_touching_the_engines(self, monkeypatch) -> None:
        """Drain is the mode where no call sees the new weights: nothing may pause while one still runs."""
        log, updaters, target = _setup(monkeypatch, in_flight=[3, 1, 0])

        metrics = maybe_pause_engines(_make_args(mode="drain"), updaters, target)

        router_calls = [e for e in log.events if e[0] == "router"]
        assert router_calls == [("router", "pd/hold")] + [("router", "pd/gate")] * 3
        first_engine_call = next(i for i, e in enumerate(log.events) if e[0] != "router")
        assert all(e[0] == "router" for e in log.events[:first_engine_call])
        assert metrics["pd_pause/drained"] == 1.0

    def test_a_drain_that_times_out_goes_on_in_place(self, monkeypatch) -> None:
        log, updaters, target = _setup(monkeypatch, in_flight=[4] * 1000)
        monkeypatch.setattr(session, "_wait_routers_drained", lambda router_urls, timeout: False)

        metrics = maybe_pause_engines(_make_args(mode="drain"), updaters, target)

        assert metrics["pd_pause/drained"] == 0.0
        assert ("p0", "flush_cache", "attempts=60") in log.events
        assert not any(e[1:] == ("abort_all_requests",) for e in log.events)

    def test_resume_continues_the_engines_before_releasing_held_calls(self, monkeypatch) -> None:
        """Calls released onto paused engines would sit in their queues and count against the next drain."""
        log, updaters, target = _setup(monkeypatch, in_flight=[0])

        metrics = maybe_resume_engines(_make_args(), updaters, target)

        assert sorted(log.events[:3]) == [
            ("d0", "continue_generation"),
            ("d1", "continue_generation"),
            ("p0", "continue_generation"),
        ]
        assert log.events[3] == ("router", "pd/release")
        assert metrics == {
            "pd_pause/held_s": 3.5,
            "pd_pause/released_waiting": 7.0,
            "pd_pause/finished_during_hold": 2.0,
            "pd_pause/still_in_flight_at_release": 1.0,
            "pd_pause/drain_p50_s": 1.0,
            "pd_pause/drain_max_s": 4.0,
        }

    @pytest.mark.parametrize("mode", ["in_place", "drain"])
    def test_nothing_is_aborted(self, monkeypatch, mode) -> None:
        log, updaters, target = _setup(monkeypatch, in_flight=[2, 0])

        maybe_pause_engines(_make_args(mode=mode), updaters, target)
        maybe_resume_engines(_make_args(mode=mode), updaters, target)

        assert not any("abort" in "".join(e) for e in log.events)

    def test_without_a_router_the_engines_still_pause(self, monkeypatch) -> None:
        log, updaters, _ = _setup(monkeypatch, in_flight=[0])
        target = PdPauseTarget(prefill_cell_ids=frozenset({"p0"}))

        maybe_pause_engines(_make_args(mode="drain"), updaters, target)
        maybe_resume_engines(_make_args(mode="drain"), updaters, target)

        assert not any(e[0] == "router" for e in log.events)
        assert ("p0", "flush_cache", "attempts=60") in log.events


ROUTERS = ("http://router:1", "http://router:2", "http://router:3", "http://router:4")


class TestPdPauseOverSeveralRouters:
    def test_every_router_holds_before_any_engine_is_touched(self, monkeypatch) -> None:
        """Each router dispatches to every engine, so one router left open keeps feeding the engines the
        others are pausing."""
        log, updaters, target = _setup(monkeypatch, in_flight=[5], routers=ROUTERS)

        metrics = maybe_pause_engines(_make_args(), updaters, target)

        assert log.events[0] == ("router", "pd/hold")
        assert log.events[1] == ("p0", "flush_cache", "attempts=60")
        assert metrics["pd_pause/in_flight_at_hold"] == 20.0
        assert metrics["pd_pause/routers_held"] == 4.0

    def test_drain_waits_for_every_router(self, monkeypatch) -> None:
        log, updaters, target = _setup(monkeypatch, in_flight=[3, 1, 0], routers=ROUTERS)

        metrics = maybe_pause_engines(_make_args(mode="drain"), updaters, target)

        assert [e for e in log.events if e[0] == "router"] == [("router", "pd/hold")] + [("router", "pd/gate")] * 3
        assert metrics["pd_pause/drained"] == 1.0

    def test_a_router_that_does_not_answer_holds_nothing_and_the_sync_goes_on(self, monkeypatch) -> None:
        log, updaters, target = _setup(monkeypatch, in_flight=[5], routers=ROUTERS, down={ROUTERS[2]})

        metrics = maybe_pause_engines(_make_args(mode="drain"), updaters, target)

        assert metrics["pd_pause/routers_held"] == 3.0
        assert metrics["pd_pause/in_flight_at_hold"] == 15.0
        assert ("p0", "flush_cache", "attempts=60") in log.events

    def test_release_reports_the_hold_across_all_routers(self, monkeypatch) -> None:
        log, updaters, target = _setup(monkeypatch, in_flight=[0], routers=ROUTERS)

        metrics = maybe_resume_engines(_make_args(), updaters, target)

        assert log.events[3] == ("router", "pd/release")
        assert metrics == {
            "pd_pause/held_s": 6.5,
            "pd_pause/released_waiting": 28.0,
            "pd_pause/finished_during_hold": 8.0,
            "pd_pause/still_in_flight_at_release": 4.0,
            "pd_pause/drain_p50_s": 4.0,
            "pd_pause/drain_max_s": 7.0,
        }


def test_router_calls_reach_every_router_at_once(monkeypatch) -> None:
    """The hold goes to all routers concurrently and keeps their order; one that fails answers None."""
    import asyncio

    started: list[str] = []

    class _Response:
        def __init__(self, url: str) -> None:
            self._url = url

        def raise_for_status(self) -> None:
            if self._url.startswith(ROUTERS[1]):
                raise RuntimeError("down")

        def json(self) -> dict:
            return {"url": self._url}

    class _Client:
        async def request(self, method: str, url: str, timeout: float) -> _Response:
            started.append(url)
            while len(started) < len(ROUTERS):
                await asyncio.sleep(0.001)
            return _Response(url)

    monkeypatch.setattr(session.GeneralHttpClientProvider, "no_keepalive_client", lambda: _Client())

    records = session._router_calls(ROUTERS, "POST", "pd/hold")

    assert records == [
        {"url": f"{ROUTERS[0]}/pd/hold"},
        None,
        {"url": f"{ROUTERS[2]}/pd/hold"},
        {"url": f"{ROUTERS[3]}/pd/hold"},
    ]
