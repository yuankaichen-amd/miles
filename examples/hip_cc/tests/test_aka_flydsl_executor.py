import json
import sys
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "aka_flydsl"))
import executor as ex  # noqa: E402


def bundle(files, entry="kernel.py"):
    return ex.BUNDLE_HEADER + json.dumps({"entry": entry, "files": files}, sort_keys=True, indent=0)


def test_bundle_accepts_flat_package():
    files = {"kernel.py": "def run(): pass\n", "buffer_ops.py": "", "notes.md": "x", "data/table.json": "{}"}
    assert ex.decode_bundle(bundle(files)) == files


@pytest.mark.parametrize("code", [
    "def run(): pass",
    bundle({"helper.py": ""}),
    bundle({"kernel.py": ""}, entry="main.py"),
    bundle({"kernel.py": "", "../x.py": ""}),
    bundle({"kernel.py": "", "__init__.py": ""}),
    bundle({"kernel.py": "", "sub/mod.py": ""}),
    bundle({"kernel.py": "", "a b.py": ""}),
])
def test_bundle_rejections(code):
    with pytest.raises(ex.Rejected):
        ex.decode_bundle(code)


def test_slot_env_selects_physical_gpu_once():
    env = ex.slot_env("5")
    assert env["ROCR_VISIBLE_DEVICES"] == "5"
    assert env["HIP_VISIBLE_DEVICES"] == env["CUDA_VISIBLE_DEVICES"] == "0"


def test_summary_reports_speedup_and_failures():
    perf = ex.summary_text({"action": "performance", "compiled": True, "correct": True, "cases": 3,
                            "speedup_geomean": 1.5, "per_case": [
                                {"case": "c1", "baseline_ms": 0.3, "candidate_ms": 0.2, "speedup": 1.5}]})
    assert "geomean speedup 1.500x" in perf and "c1: baseline 0.3000 ms" in perf
    bad = ex.summary_text({"action": "correctness", "compiled": True, "correct": False, "cases": 3,
                           "reason": "1 case(s) failed", "failed_cases": [
                               {"case": "c2", "kind": "mismatch", "detail": "max err 3.0"}]})
    assert "correctness: FAIL" in bad and "c2: mismatch: max err 3.0" in bad
    assert ex.summary_text({"compiled": False, "reason": "SyntaxError"}).startswith("compile: FAIL")
    no_method = ex.summary_text({"action": "performance", "compiled": True, "correct": True,
                                 "method_mismatches": ["c1"]})
    assert "no speedup" in no_method
    assert len(ex.summary_text({"compiled": False, "reason": "x" * 10000})) <= ex.SUMMARY_CHARS


class Upstream(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    seen: list = []

    def log_message(self, *args):
        pass

    def _send(self, obj):
        data = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):  # noqa: N802
        assert self.headers["authorization"] == "Bearer tok"
        self._send({"ok": True, "executors": [{"executor": "aka_flydsl", "workers": 8, "healthy": 8}]})

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        Upstream.seen.append((self.server.server_port, self.path))
        self._send({"passed": True, "echo": body["task_id"]})


def serve(handler):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def call(url, body=None, token="tok"):
    request = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None,
                                     headers={"authorization": f"Bearer {token}"})
    try:
        with urllib.request.urlopen(request, timeout=10) as reply:
            return reply.status, json.loads(reply.read())
    except urllib.error.HTTPError as exc:
        return exc.code, None


def test_route_forwards_and_aggregates_health():
    ups = [serve(Upstream), serve(Upstream)]
    route = ex.Route([f"http://127.0.0.1:{u.server_port}" for u in ups], "tok")
    front = serve(ex.make_route_handler(route, "tok"))
    base = f"http://127.0.0.1:{front.server_port}"
    status, health = call(f"{base}/health")
    assert status == 200 and health["ok"] and len(health["executors"]) == 2
    assert all(e["executor"] == "aka_flydsl" and e["upstream"] for e in health["executors"])
    status, reply = call(f"{base}/tool/correctness", {"task_id": "t"})
    assert status == 200 and reply == {"passed": True, "echo": "t"}
    assert call(f"{base}/health", token="wrong")[0] == 401
    ups[1].shutdown()
    ups[1].server_close()
    status, health = call(f"{base}/health")
    assert status == 200 and not health["ok"]
    assert sorted(e["healthy"] for e in health["executors"]) == [0, 8]
