"""NFS state shared by the pool's cell jobs and the trainer job. No manager process: every operation is an
atomic create (O_EXCL) or rename of a small file, so any process may die at any point.

Layout under ``<root>`` (``/shared_inference/yuankach/glm53/pool/<run>``)::

    claims/<epoch>/<idx>.json        prompt claim {cell, lease_until}; O_EXCL create, removed on release
    done/<epoch>/<idx>               prompt finished (its group is in groups/ or was filtered)
    groups/<gid>.pt                  finished groups, DurableDataBuffer format (versions = publish counter P)
    consumed/<rollout_id>/<gid>.pt   claimed by the trainer for that step
    dropped/<reason>/<gid>.pt
    cells/<cell>.json                heartbeat {job, nodes, t, t_end, state}
    engines/<cell>.<host>.json       engine record {url, session, tp, publish, state, t}
    weights/current.json             {publish, rollout_id, job, t}: the newest completed push
    weights/history.jsonl            one line per completed push {publish, rollout_id, job, start_iter, t}
    trainer.json                     trainer heartbeat {job, t, start_iter}

``publish`` (P) increases by one on every completed push across all trainer jobs, so engine versions never go
backwards when a trainer resumes from an older checkpoint. ``rollout_id`` is the step whose weights were pushed.
"""

from __future__ import annotations

import errno
import json
import os
import socket
import time
from dataclasses import dataclass


def _atomic_json(path: str, obj) -> None:
    tmp = f"{path}.tmp.{socket.gethostname()}.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.rename(tmp, path)


def _read_json(path: str):
    try:
        with open(path) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


@dataclass
class Claim:
    epoch: int
    idx: int


class PoolStore:
    def __init__(self, root: str, *, lease_s: float = 3600.0, stale_s: float = 300.0):
        self.root = root
        self.lease_s = lease_s
        self.stale_s = stale_s
        for sub in ("claims", "done", "groups", "consumed", "dropped", "cells", "engines", "weights"):
            os.makedirs(os.path.join(root, sub), exist_ok=True)

    def p(self, *parts: str) -> str:
        return os.path.join(self.root, *parts)

    # ------------------------------------------------------------------ claims

    # A prompt's claim is a chain of generations claims/<epoch>/<idx>.<g>.json; the highest existing g is the
    # current one. Every change (claim, takeover, release) creates g+1 with link(), which publishes a complete file
    # and fails if it exists, so exactly one contender wins each generation; nothing is ever renamed or deleted.
    # Exactly-once results are enforced separately by mark_done's O_EXCL done marker.

    def _claim_path(self, epoch: int, idx: int, g: int) -> str:
        return self.p("claims", str(epoch), f"{idx}.{g}.json")

    def _current(self, epoch: int, idx: int) -> tuple[int, dict | None]:
        g = -1
        while os.path.exists(self._claim_path(epoch, idx, g + 1)):
            g += 1
        return g, (_read_json(self._claim_path(epoch, idx, g)) if g >= 0 else None)

    def _link_generation(self, epoch: int, idx: int, g: int, rec: dict) -> bool:
        path = self._claim_path(epoch, idx, g)
        tmp = f"{path}.tmp.{socket.gethostname()}.{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump(rec, f)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp, path)
            return True
        except FileExistsError:
            return False
        finally:
            os.remove(tmp)

    def try_claim(self, epoch: int, idx: int, cell: str, now: float | None = None) -> bool:
        """Claim one prompt: free, released, lease expired, or held by a dead cell. A done prompt is never claimed."""
        now = time.time() if now is None else now
        if self.is_done(epoch, idx):
            return False
        os.makedirs(self.p("claims", str(epoch)), exist_ok=True)
        g, cur = self._current(epoch, idx)
        if g >= 0 and (cur is None or not self._claim_free(cur, now)):
            return False
        if not self._link_generation(epoch, idx, g + 1, {"cell": cell, "lease_until": now + self.lease_s, "t": now}):
            return False
        return not self.is_done(epoch, idx)

    def _claim_free(self, claim: dict, now: float) -> bool:
        if claim.get("cell") is None or claim.get("lease_until", 0) < now:
            return True
        return not self.cell_alive(claim["cell"], now)

    def holds(self, epoch: int, idx: int, cell: str) -> bool:
        _, cur = self._current(epoch, idx)
        return cur is not None and cur.get("cell") == cell

    def release(self, epoch: int, idx: int, cell: str) -> bool:
        g, cur = self._current(epoch, idx)
        if cur is None or cur.get("cell") != cell:
            return False
        return self._link_generation(epoch, idx, g + 1, {"cell": None, "released_by": cell, "t": time.time()})

    def mark_done(self, epoch: int, idx: int, cell: str) -> bool:
        """Returns True for exactly one caller per prompt; only that caller may publish the prompt's group."""
        d = self.p("done", str(epoch))
        os.makedirs(d, exist_ok=True)
        try:
            fd = os.open(os.path.join(d, str(idx)), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            return False
        with os.fdopen(fd, "w") as f:
            f.write(cell)
        return True

    def is_done(self, epoch: int, idx: int) -> bool:
        return os.path.exists(self.p("done", str(epoch), str(idx)))

    def release_cell(self, cell: str) -> int:
        n = 0
        for epoch in os.listdir(self.p("claims")):
            if not epoch.isdigit():
                continue
            idxs = {int(name.split(".")[0]) for name in os.listdir(self.p("claims", epoch)) if name.endswith(".json")}
            for idx in sorted(idxs):
                if not self.is_done(int(epoch), idx) and self.release(int(epoch), idx, cell):
                    n += 1
        return n

    # ------------------------------------------------------- cells and engines

    def heartbeat_cell(self, cell: str, **info) -> None:
        _atomic_json(self.p("cells", f"{cell}.json"), {"cell": cell, "t": time.time(), **info})

    def cell_alive(self, cell: str, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        hb = _read_json(self.p("cells", f"{cell}.json"))
        return hb is not None and hb.get("state") != "gone" and now - hb.get("t", 0) < self.stale_s

    def live_cells(self, now: float | None = None) -> list[str]:
        return sorted(n[:-5] for n in os.listdir(self.p("cells")) if n.endswith(".json") and self.cell_alive(n[:-5], now))

    def register_engine(self, cell: str, host: str, **info) -> None:
        _atomic_json(self.p("engines", f"{cell}.{host}.json"), {"cell": cell, "host": host, "t": time.time(), **info})

    def engines(self, *, live_only: bool = True, now: float | None = None) -> list[dict]:
        out = []
        for name in sorted(os.listdir(self.p("engines"))):
            if not name.endswith(".json"):
                continue
            rec = _read_json(self.p("engines", name))
            if rec is None or (live_only and (rec.get("state") == "gone" or not self.cell_alive(rec["cell"], now))):
                continue
            out.append(rec)
        return out

    def set_engine_state(self, cell: str, host: str, **fields) -> None:
        path = self.p("engines", f"{cell}.{host}.json")
        rec = _read_json(path)
        if rec is not None:
            rec.update(fields, t=time.time())
            _atomic_json(path, rec)

    def heartbeat_trainer(self, **info) -> None:
        _atomic_json(self.p("trainer.json"), {"t": time.time(), **info})

    def trainer_alive(self, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        hb = _read_json(self.p("trainer.json"))
        return hb is not None and now - hb.get("t", 0) < self.stale_s

    # ---------------------------------------------------------------- weights

    def current_publish(self) -> int:
        cur = _read_json(self.p("weights", "current.json"))
        return int(cur["publish"]) if cur else 0

    def next_publish(self) -> int:
        """The counter the next push will carry. Only the trainer pushes, and only one trainer job runs."""
        return self.current_publish() + 1

    def commit_publish(self, publish: int, rollout_id: int, job: str, start_iter: int | None) -> None:
        if publish <= self.current_publish():
            raise ValueError(f"publish {publish} <= current {self.current_publish()}")
        rec = {"publish": publish, "rollout_id": rollout_id, "job": job, "start_iter": start_iter, "t": time.time()}
        with open(self.p("weights", "history.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")
            f.flush()
            os.fsync(f.fileno())
        _atomic_json(self.p("weights", "current.json"), rec)

    def history(self) -> list[dict]:
        try:
            with open(self.p("weights", "history.jsonl")) as f:
                return [json.loads(line) for line in f if line.strip()]
        except FileNotFoundError:
            return []

    def lineage(self, iteration: int | None) -> set[int]:
        """Publish counters whose weights are ancestors of checkpoint ``iteration`` (or equal to it).

        A push with rollout_id r carries the weights after training step r; a job's first push re-publishes the
        checkpoint it loaded (rollout_id == start_iter). Checkpoint K was trained by the newest job that pushed K
        with start_iter < K. That job's pushes with r <= K are on the branch, every load-push of K is, and so is the
        lineage of the checkpoint that job started from. Publish 0 (engines on the base weights before any push) is
        on the branch only when the walk reaches a job that started from base.
        """
        hist = self.history()
        out: set[int] = set()
        k = iteration
        while k is not None:
            out.update(h["publish"] for h in hist if h["rollout_id"] == k and h["start_iter"] == k)
            trained = [h for h in hist if h["rollout_id"] == k and (h["start_iter"] is None or h["start_iter"] < k)]
            if not trained:
                return out
            newest = max(trained, key=lambda h: h["publish"])
            out.update(h["publish"] for h in hist if h["job"] == newest["job"] and h["rollout_id"] <= k)
            k = newest["start_iter"]
        out.add(0)
        return out

    # ----------------------------------------------------------------- groups

    def ready_groups(self) -> int:
        return sum(1 for n in os.listdir(self.p("groups")) if n.endswith(".pt"))

    def backpressure(self, max_ready_groups: int) -> bool:
        return self.ready_groups() >= max_ready_groups


def ensure_dir_writable(path: str) -> None:
    os.makedirs(path, exist_ok=True)
    probe = os.path.join(path, f".probe.{socket.gethostname()}.{os.getpid()}")
    try:
        with open(probe, "w") as f:
            f.write("ok")
        os.remove(probe)
    except OSError as e:
        raise OSError(errno.EACCES, f"pool root {path} not writable: {e}") from e
