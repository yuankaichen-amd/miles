import asyncio

from miles.router.infera.dispatch_gate import DispatchGate


class _Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


class _App:
    """An ASGI app whose calls finish when the test says so."""

    def __init__(self) -> None:
        self.started: list[str] = []
        self.finish: dict[str, asyncio.Event] = {}

    async def __call__(self, scope, receive, send) -> None:
        name = scope["name"]
        self.started.append(name)
        self.finish.setdefault(name, asyncio.Event())
        await self.finish[name].wait()


def _scope(name: str, path: str = "/v1/chat/completions", method: str = "POST") -> dict:
    return {"type": "http", "method": method, "path": path, "name": name}


async def _settle() -> None:
    for _ in range(5):
        await asyncio.sleep(0)


def _run(coro) -> None:
    asyncio.run(coro)


def test_held_calls_wait_and_are_dispatched_on_release() -> None:
    """A call dispatched while the engines are paused would land on a prefill engine being flushed."""

    async def body() -> None:
        app, clock = _App(), _Clock()
        gate = DispatchGate(app, clock=clock)
        held = gate.hold()
        assert held["held"] and held["in_flight"] == 0
        task = asyncio.create_task(gate(_scope("late"), None, None))
        await _settle()
        assert app.started == []
        assert gate.state()["waiting"] == 1

        clock.now += 4.0
        record = gate.release()
        await _settle()
        assert app.started == ["late"]
        assert record["held_s"] == 4.0 and record["released_waiting"] == 1
        app.finish["late"].set()
        await task

    _run(body())


def test_drain_times_the_calls_in_flight_at_the_hold() -> None:
    """The drain mode waits on exactly these calls; its length is the pause the run pays."""

    async def body() -> None:
        app, clock = _App(), _Clock()
        gate = DispatchGate(app, clock=clock)
        tasks = [asyncio.create_task(gate(_scope(n), None, None)) for n in ("a", "b", "c")]
        await _settle()
        assert gate.hold()["in_flight"] == 3

        for name, dt in (("a", 1.0), ("b", 2.0), ("c", 6.0)):
            clock.now += dt
            app.finish[name].set()
            await _settle()
        assert gate.state()["in_flight"] == 0
        clock.now += 1.0
        record = gate.release()
        assert record["in_flight_at_hold"] == 3
        assert record["finished_during_hold"] == 3
        assert record["drain"] == {"p50_s": 3.0, "max_s": 9.0}
        assert record["still_in_flight"] == 0
        assert record["held_s"] == 10.0
        await asyncio.gather(*tasks)

    _run(body())


def test_calls_spanning_the_release_are_reported_as_still_in_flight() -> None:
    """in_place keeps calls running over the update: they finish after the gate opens."""

    async def body() -> None:
        app, clock = _App(), _Clock()
        gate = DispatchGate(app, clock=clock)
        task = asyncio.create_task(gate(_scope("long"), None, None))
        await _settle()
        gate.hold()
        clock.now += 2.0
        record = gate.release()
        assert record["still_in_flight"] == 1 and record["drain"] == {"p50_s": None, "max_s": None}
        clock.now += 3.0
        app.finish["long"].set()
        await task
        assert gate._spanning == []

    _run(body())


def test_admin_paths_pass_while_held() -> None:
    """The trainer's own gate calls and worker registration must not wait behind the gate."""

    async def body() -> None:
        app = _App()
        gate = DispatchGate(app)
        gate.hold()
        for scope in (_scope("w", path="/workers"), _scope("g", path="/pd/gate", method="GET")):
            app.finish[scope["name"]] = asyncio.Event()
            app.finish[scope["name"]].set()
            await asyncio.wait_for(gate(scope, None, None), timeout=1)
        assert app.started == ["w", "g"]

    _run(body())


def test_release_without_a_hold_is_a_no_op() -> None:
    gate = DispatchGate(_App())
    assert gate.release() == {"held": False}
    assert gate.state()["held"] is False
