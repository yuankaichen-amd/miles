"""Offline tests for flydsl_rl.pool.store (no GPU, no torch). Run with a TMPDIR on NFS to exercise NFS semantics:
    python3 flydsl_rl/pool/tests/test_store.py
"""

import multiprocessing as mp
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))
from flydsl_rl.pool.store import PoolStore  # noqa: E402


def _racer(root, cell, n_prompts, q):
    s = PoolStore(root)
    s.heartbeat_cell(cell, state="run")
    got = [i for i in range(n_prompts) if s.try_claim(0, i, cell)]
    q.put((cell, got))


def test_claim_race():
    root = tempfile.mkdtemp()
    q = mp.Queue()
    procs = [mp.Process(target=_racer, args=(root, f"c{i}", 200, q)) for i in range(8)]
    for p in procs:
        p.start()
    results = [q.get() for _ in procs]
    for p in procs:
        p.join()
    owners = {}
    for cell, got in results:
        for i in got:
            assert i not in owners, f"prompt {i} claimed by {owners[i]} and {cell}"
            owners[i] = cell
    assert sorted(owners) == list(range(200)), "every prompt claimed exactly once"


def test_break_race():
    """Eight cells race to take over 200 prompts held by a dead cell: each is still claimed exactly once."""
    root = tempfile.mkdtemp()
    s = PoolStore(root)
    s.heartbeat_cell("dead", state="run")
    for i in range(200):
        assert s.try_claim(0, i, "dead")
    s.heartbeat_cell("dead", state="gone")
    q = mp.Queue()
    procs = [mp.Process(target=_racer, args=(root, f"c{i}", 200, q)) for i in range(8)]
    for p in procs:
        p.start()
    results = [q.get() for _ in procs]
    for p in procs:
        p.join()
    owners = {}
    for cell, got in results:
        for i in got:
            assert i not in owners, f"prompt {i} taken over by {owners[i]} and {cell}"
            owners[i] = cell
    assert sorted(owners) == list(range(200))
    for i in range(200):
        assert PoolStore(root).try_claim(0, i, "late") is False


def test_lease_and_dead_cell():
    root = tempfile.mkdtemp()
    s = PoolStore(root, lease_s=100, stale_s=50)
    s.heartbeat_cell("a", state="run")
    s.heartbeat_cell("b", state="run")
    assert s.try_claim(0, 1, "a")
    assert not s.try_claim(0, 1, "b"), "live lease holds"
    assert s.try_claim(0, 1, "b", now=time.time() + 101) is True, "expired lease is broken"
    assert s.try_claim(0, 2, "a")
    s.heartbeat_cell("a", state="gone")
    assert s.try_claim(0, 2, "b"), "a cell that left releases its claims implicitly"


def test_done_never_reclaimed_and_release():
    root = tempfile.mkdtemp()
    s = PoolStore(root)
    s.heartbeat_cell("a", state="run")
    s.heartbeat_cell("b", state="run")
    assert s.try_claim(1, 5, "a")
    assert s.mark_done(1, 5, "a")
    assert not s.mark_done(1, 5, "b"), "second finisher of a prompt loses"
    assert not s.try_claim(1, 5, "b")
    for i in range(3):
        assert s.try_claim(1, 10 + i, "a")
    assert s.release_cell("a") == 3
    assert s.try_claim(1, 10, "b")
    assert not s.release(1, 10, "a"), "release by a non-owner is a no-op"
    assert s.holds(1, 10, "b")
    assert s.release(1, 10, "b") and s.try_claim(1, 10, "a"), "a released prompt is claimable again"


def _finisher(root, cell, n, q):
    s = PoolStore(root)
    q.put((cell, [i for i in range(n) if s.mark_done(0, i, cell)]))


def test_mark_done_race():
    root = tempfile.mkdtemp()
    q = mp.Queue()
    procs = [mp.Process(target=_finisher, args=(root, f"c{i}", 100, q)) for i in range(8)]
    for p in procs:
        p.start()
    results = [q.get() for _ in procs]
    for p in procs:
        p.join()
    won = [i for _, got in results for i in got]
    assert sorted(won) == list(range(100)), "each prompt finished exactly once"


def test_engines_live_filter():
    root = tempfile.mkdtemp()
    s = PoolStore(root, stale_s=50)
    s.heartbeat_cell("a", state="run")
    s.register_engine("a", "h1", url="http://h1:30000", publish=0, state="ready")
    s.register_engine("zz", "h9", url="http://h9:30000", publish=0, state="ready")
    assert [e["host"] for e in s.engines()] == ["h1"], "engines of cells without a heartbeat are not live"
    s.set_engine_state("a", "h1", state="stale")
    assert s.engines()[0]["state"] == "stale"
    assert s.live_cells() == ["a"]
    assert s.live_cells(now=time.time() + 60) == []


def test_publish_and_lineage():
    root = tempfile.mkdtemp()
    s = PoolStore(root)
    # job1 from base: pushes after steps 0..5; checkpoint 3 saved, crashed after step 5.
    for r in range(6):
        s.commit_publish(s.next_publish(), r, "j1", None)  # P 1..6 = steps 0..5
    try:
        s.commit_publish(3, 9, "j1", None)
        raise AssertionError("non-monotonic publish accepted")
    except ValueError:
        pass
    # job2 resumes from 3: load push of 3 (P7), then steps 4..7 (P8..11); checkpoint 6 saved, crashed at 7.
    s.commit_publish(s.next_publish(), 3, "j2", 3)
    for r in range(4, 8):
        s.commit_publish(s.next_publish(), r, "j2", 3)
    # job3 resumes from 6: load push (P12), step 7 (P13).
    s.commit_publish(s.next_publish(), 6, "j3", 6)
    s.commit_publish(s.next_publish(), 7, "j3", 6)
    assert s.current_publish() == 13
    assert s.lineage(6) == {0, 1, 2, 3, 4, 7, 8, 9, 10, 12}, s.lineage(6)
    assert s.lineage(3) == {0, 1, 2, 3, 4, 7}, s.lineage(3)
    assert s.lineage(7) == {0, 1, 2, 3, 4, 7, 8, 9, 10, 12, 13}, s.lineage(7)
    assert s.lineage(None) == {0}
    assert s.lineage(99) == set(), "a checkpoint the pool never saw pushed"


def test_backpressure():
    root = tempfile.mkdtemp()
    s = PoolStore(root)
    for i in range(3):
        open(s.p("groups", f"g{i}.pt"), "w").close()
    open(s.p("groups", "g9.pt.tmp.x.1"), "w").close()
    assert s.ready_groups() == 3
    assert s.backpressure(3) and not s.backpressure(4)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t0 = time.time()
        t()
        print(f"PASS {t.__name__} {time.time() - t0:.2f}s", flush=True)
    print(f"{len(tests)}/{len(tests)} passed")
