# Weight-sync debug hooks, on PYTHONPATH only when MILES_WS_DEBUG_DIR is set (run_397b.sh). Each process appends
# JSON lines to MILES_WS_DEBUG_DIR/server.<host>.<pid>.jsonl. Changes no setting; only records:
#   - SGLang HTTP requests to weight-update routes: start, end, status, elapsed, and a client disconnect seen mid-request
#   - SGLang scheduler update_weights_from_distributed / begin / end: elapsed and any traceback
#   - uvicorn keep-alive timeouts: which peer's idle connection the server closed, and when
#   - with WS_DEBUG_FAULTHANDLER=1, faulthandler tracebacks on fatal signals, in MILES_WS_DEBUG_DIR/fault/<host>/;
#     every Python process opens one, so a file still empty at exit is removed
import atexit
import importlib.abc
import importlib.machinery
import importlib.util
import json
import os
import socket
import sys
import time
import traceback

_DIR = os.environ.get("MILES_WS_DEBUG_DIR")
_HOST = socket.gethostname()
_fd = None


def _log(event, **fields):
    global _fd
    if _fd is None:
        _fd = os.open(f"{_DIR}/server.{_HOST}.{os.getpid()}.jsonl", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    os.write(_fd, (json.dumps({"t": time.time(), "host": _HOST, "pid": os.getpid(), "event": event, **fields}) + "\n").encode())


def _patch_http_server(mod):
    class WeightRouteLogger:
        def __init__(self, app):
            self.app = app

        async def __call__(self, scope, receive, send):
            path = scope.get("path", "") if scope.get("type") == "http" else ""
            if "weight" not in path:
                return await self.app(scope, receive, send)
            t0 = time.time()
            peer = "%s:%s" % tuple(scope.get("client") or ("?", "?"))
            state = {"status": None, "done": False}
            _log("http_start", path=path, peer=peer)

            async def recv():
                msg = await receive()
                if msg.get("type") == "http.disconnect" and not state["done"]:
                    _log("http_client_disconnect", path=path, peer=peer, after_s=time.time() - t0)
                return msg

            async def snd(msg):
                if msg.get("type") == "http.response.start":
                    state["status"] = msg.get("status")
                if msg.get("type") == "http.response.body" and not msg.get("more_body"):
                    state["done"] = True
                try:
                    await send(msg)
                except Exception as e:
                    _log("http_send_error", path=path, peer=peer, error=repr(e), after_s=time.time() - t0)
                    raise

            try:
                await self.app(scope, recv, snd)
            except BaseException as e:
                _log("http_error", path=path, peer=peer, elapsed=time.time() - t0, error=repr(e),
                     tb=traceback.format_exc())
                raise
            _log("http_end", path=path, peer=peer, status=state["status"], elapsed=time.time() - t0)

    mod.app.add_middleware(WeightRouteLogger)


def _wrap(cls, name, event):
    orig = getattr(cls, name)

    def wrapper(self, *a, **k):
        t0 = time.time()
        req = a[0] if a else None
        n = len(getattr(req, "names", None) or [])
        try:
            out = orig(self, *a, **k)
        except BaseException as e:
            _log(event, phase="raise", elapsed=time.time() - t0, n_names=n, error=repr(e), tb=traceback.format_exc())
            raise
        ok = getattr(out, "success", None)
        if ok is None and isinstance(out, tuple) and out:
            ok = out[0]
        _log(event, phase="return", elapsed=time.time() - t0, n_names=n, success=ok,
             message=str(getattr(out, "message", ""))[:500] if ok is False else None)
        return out

    setattr(cls, name, wrapper)


def _patch_weight_updater(mod):
    cls = mod.SchedulerWeightUpdaterManager
    for name in ("update_weights_from_distributed", "begin_weight_update", "end_weight_update",
                 "init_weights_update_group", "destroy_weights_update_group"):
        if hasattr(cls, name):
            _wrap(cls, name, "sched_" + name)


def _patch_uvicorn(mod):
    for cls_name in ("HttpToolsProtocol", "H11Protocol"):
        cls = getattr(mod, cls_name, None)
        if cls is None or not hasattr(cls, "timeout_keep_alive_handler"):
            continue
        orig = cls.timeout_keep_alive_handler

        def handler(self, _orig=orig):
            _log("keepalive_close", peer="%s:%s" % tuple(self.client or ("?", "?")))
            return _orig(self)

        cls.timeout_keep_alive_handler = handler


_HOOKS = {
    "sglang.srt.entrypoints.http_server": _patch_http_server,
    "sglang.srt.managers.scheduler_components.weight_updater": _patch_weight_updater,
    "uvicorn.protocols.http.httptools_impl": _patch_uvicorn,
    "uvicorn.protocols.http.h11_impl": _patch_uvicorn,
}


class _PostImport(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path, target=None):
        if name not in _HOOKS:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return None
        self._orig_loaders = getattr(self, "_orig_loaders", {})
        self._orig_loaders[name] = spec.loader
        spec.loader = self
        return spec

    def create_module(self, spec):
        return self._orig_loaders[spec.name].create_module(spec)

    def exec_module(self, module):
        self._orig_loaders[module.__name__].exec_module(module)
        try:
            _HOOKS[module.__name__](module)
            _log("hook_installed", module=module.__name__)
        except Exception as e:
            _log("hook_failed", module=module.__name__, error=repr(e), tb=traceback.format_exc())


def _chain_next_sitecustomize():
    here = os.path.dirname(os.path.abspath(__file__))
    rest = [p for p in sys.path if os.path.abspath(p or ".") != here]
    spec = importlib.machinery.PathFinder.find_spec("sitecustomize", rest)
    if spec and spec.origin and os.path.abspath(spec.origin) != os.path.abspath(__file__):
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)


def _enable_faulthandler():
    import faulthandler

    fault_dir = f"{_DIR}/fault/{_HOST}"
    os.makedirs(fault_dir, exist_ok=True)
    path = f"{fault_dir}/{os.getpid()}.txt"
    f = open(path, "a")
    faulthandler.enable(f, all_threads=True)

    def _unlink_if_empty():
        try:
            if os.fstat(f.fileno()).st_size == 0:
                os.unlink(path)
        except OSError:
            pass

    atexit.register(_unlink_if_empty)


if _DIR:
    try:
        os.makedirs(_DIR, exist_ok=True)
        if os.environ.get("WS_DEBUG_FAULTHANDLER") == "1":
            _enable_faulthandler()
        sys.meta_path.insert(0, _PostImport())
    except Exception:
        pass
_chain_next_sitecustomize()
