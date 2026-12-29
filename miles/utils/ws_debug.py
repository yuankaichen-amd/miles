"""Weight-sync debug records, on only when MILES_WS_DEBUG_DIR is set.

Each process appends JSON lines to MILES_WS_DEBUG_DIR/client.<host>.<pid>.jsonl: one line per weight-update HTTP
call (engine URL, elapsed, outcome, and how long that engine's last call had been finished, which tells a reused
keep-alive connection the server may just have closed) and one per NCCL broadcast of a bucket.
"""

import json
import os
import socket
import time
import traceback
from contextlib import contextmanager

_DIR = os.environ.get("MILES_WS_DEBUG_DIR")
_HOST = socket.gethostname()
_fd: int | None = None
_last_done: dict[str, float] = {}
_seq = 0


def enabled() -> bool:
    return bool(_DIR)


def _log(event: str, **fields) -> None:
    global _fd
    if _fd is None:
        os.makedirs(_DIR, exist_ok=True)
        _fd = os.open(f"{_DIR}/client.{_HOST}.{os.getpid()}.jsonl", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    os.write(_fd, (json.dumps({"t": time.time(), "event": event, **fields}) + "\n").encode())


def record(event: str, **fields) -> None:
    if _DIR:
        _log(event, **fields)


@contextmanager
def http_call(url: str, endpoint: str, **fields):
    global _seq
    _seq += 1
    seq = _seq
    t0 = time.time()
    last = _last_done.get(url)
    idle = None if last is None else t0 - last
    status = "ok"
    try:
        yield
    except BaseException as e:
        status = type(e).__name__
        cause = e.__cause__ or e.__context__
        _log("http_fail", url=url, endpoint=endpoint, seq=seq, elapsed=time.time() - t0, idle_before=idle,
             error=repr(e), cause=repr(cause) if cause else None, tb=traceback.format_exc(), **fields)
        raise
    finally:
        _last_done[url] = time.time()
        if status == "ok":
            _log("http_ok", url=url, endpoint=endpoint, seq=seq, elapsed=_last_done[url] - t0, idle_before=idle,
                 **fields)


@contextmanager
def broadcast(n_engines: int, nbytes: int):
    if not _DIR:
        yield
        return
    t0 = time.time()
    try:
        yield
    except BaseException as e:
        _log("bcast_fail", elapsed=time.time() - t0, nbytes=nbytes, n_engines=n_engines, error=repr(e))
        raise
    _log("bcast_ok", elapsed=time.time() - t0, nbytes=nbytes, n_engines=n_engines)
