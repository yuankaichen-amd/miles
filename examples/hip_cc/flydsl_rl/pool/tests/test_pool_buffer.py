"""Offline tests for flydsl_rl.pool.pool_buffer (CPU only; run inside the miles image).

python3 flydsl_rl/pool/tests/test_pool_buffer.py
"""

import asyncio
import json
import os
import random
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "..")))  # examples/hip_cc
sys.path.insert(0, HERE)

from test_durable_buffer import N, make_args, make_group, run, write_ckpt  # noqa: E402

from flydsl_rl.pool import pool_buffer as pb  # noqa: E402
from flydsl_rl.pool.store import PoolStore  # noqa: E402
from miles.rollout.data_source import pop_first  # noqa: E402
from miles.rollout.fully_async_data_buffer import DataBufferConstructorInput  # noqa: E402


def env(root, cell=None, **extra):
    os.environ["POOL_ROOT"] = root
    if cell:
        os.environ["POOL_CELL_ID"] = cell
    os.environ.update({k: str(v) for k, v in extra.items()})


def claim_source(root, cell):
    env(root, cell)
    ds = pb.PoolClaimDataSource.__new__(pb.PoolClaimDataSource)
    ds.args = make_args(None)
    ds.args.n_samples_per_prompt = N
    ds.epoch_id = ds.sample_group_index = ds.sample_index = ds.sample_offset = 0
    ds.metadata, ds.dataset, ds.buffer, ds.buffer_filter = {}, None, [], pop_first
    ds._pool, ds._cell_id, ds.claim_skipped = PoolStore(root), cell, 0
    ds.stats = pb.PoolTaskStats(ds._pool.p("task-stats"))
    ds.step, ds.cap, ds.rng, ds.drawn, ds.skipped = 0.4, 0.8, random.Random(0), 0, 0
    return ds


def cell_buffer(root, cell, recycled=None):
    env(root, cell)
    return pb.CellPublishBuffer(
        DataBufferConstructorInput(args=make_args(None), unused_handler_fn=(recycled.append if recycled is not None else (lambda pg: None)))
    )


def consumer(root, ckpt):
    env(root)
    return pb.PoolConsumerBuffer(DataBufferConstructorInput(args=make_args(ckpt), unused_handler_fn=lambda pg: None))


def heartbeat(root, *cells):
    s = PoolStore(root)
    for c in cells:
        s.heartbeat_cell(c, state="run")
    return s


def group_for(gidx, version):
    g = make_group(gidx * N, version=version)
    for s in g.group + g.prompt_group:
        s.group_index = gidx
    return g


# ---------------------------------------------------------------------------- tests


def test_cells_claim_disjoint_prompts():
    root = tempfile.mkdtemp()
    heartbeat(root, "a", "b")
    a, b = claim_source(root, "a"), claim_source(root, "b")
    got = {"a": [], "b": []}
    for _ in range(10):
        for name, ds in (("a", a), ("b", b)):
            [g] = ds.get_samples(1)
            got[name].append(g[0].group_index)
    assert not set(got["a"]) & set(got["b"]), got
    assert sorted(got["a"] + got["b"]) == list(range(20)), got
    # a recycled (retried) group stays with the cell that holds it
    retry = make_group(0, 1).prompt_group
    for s in retry:
        s.group_index = got["a"][0]
    a.add_samples([retry])
    [again] = a.get_samples(1)
    assert again[0].group_index == got["a"][0]


def test_task_skips_are_used_up_pool_wide():
    root = tempfile.mkdtemp()
    heartbeat(root, "a", "b")
    a, b = claim_source(root, "a"), claim_source(root, "b")
    a.skip_probability = lambda task: 1.0 if a.drawn <= 3 else 0.0  # a skips its first three draws
    [g] = a.get_samples(1)
    assert g[0].group_index == 3 and a.skipped == 3
    assert all(PoolStore(root).is_done(pb.CLAIM_EPOCH, i) for i in range(3))
    got = [b.get_samples(1)[0][0].group_index for _ in range(3)]
    assert got == [4, 5, 6] and b.claim_skipped == 4, (got, b.claim_skipped)


def test_task_stats_merge_cells_in_time_order():
    root = tempfile.mkdtemp()
    d = os.path.join(root, "task-stats")
    os.makedirs(d)
    seed = os.path.join(root, "seed.jsonl")
    rows = {seed: [(1, False)], os.path.join(d, "a.jsonl"): [(2, False), (5, True)], os.path.join(d, "b.jsonl"): [(3, False), (6, False)]}
    for path, rs in rows.items():
        with open(path, "w") as f:
            for t, kept in rs:
                f.write(json.dumps({"t": t, "task_id": "k", "kept": kept}) + "\n")
    st = pb.PoolTaskStats(d, [seed])
    st.refresh()
    assert st.outcomes["k"] == [False, False, False, True, False] and st.streak("k") == 1
    with open(os.path.join(d, "a.jsonl"), "a") as f:
        f.write(json.dumps({"t": 7, "task_id": "k", "kept": False}) + "\n")
        f.write('{"t": 8, "task_id": "k"')  # a partial line is left for the next refresh
    st.refresh()
    assert st.streak("k") == 2


def test_publish_exactly_once_and_filtered_done():
    root = tempfile.mkdtemp()
    s = heartbeat(root, "a", "b")
    ba, bb = cell_buffer(root, "a"), cell_buffer(root, "b")
    run(ba.put(group_for(3, version=0)))
    run(bb.put(group_for(3, version=0)))  # a second cell finishing the same prompt
    assert ba.published == 1 and bb.duplicates == 1
    assert os.listdir(s.p("groups")) == ["g0000000003.pt"]
    bad = group_for(4, version=0)
    for x in bad.group:
        x.reward = None
    run(ba.put(bad))
    assert ba.filtered == 1 and s.is_done(0, 4), "a filtered prompt is used up"
    assert not os.path.exists(s.p("groups", "g0000000004.pt"))


def test_backpressure_blocks_producer():
    root = tempfile.mkdtemp()
    heartbeat(root, "a")
    env(root, "a", POOL_MAX_READY_GROUPS=2)
    buf = cell_buffer(root, "a")
    run(buf.put(group_for(0, 0)))

    async def second():
        await asyncio.wait_for(buf.put(group_for(1, 0)), timeout=3)

    try:
        run(second())
        raise AssertionError("put returned while the store was full")
    except asyncio.TimeoutError:
        pass
    assert buf.published == 2, "the group is published, then the producer waits"
    del os.environ["POOL_MAX_READY_GROUPS"]


def test_consumer_trains_from_cells_and_survives_restart():
    root, ckpt = tempfile.mkdtemp(), tempfile.mkdtemp()
    s = heartbeat(root, "a")
    cell = cell_buffer(root, "a")
    # trainer job 1 from base. Its driver records each publish before the push: P1 re-pushes the base weights
    # (rollout -1), P(k+2) carries the weights after step k. Engine, driver and group versions are all global.
    for gidx in range(6):
        run(cell.put(group_for(gidx, version=0)))
    c1 = consumer(root, ckpt)
    assert c1._base == 0 and 0 in c1._valid
    run(c1.ingest_once())
    s.commit_publish(1, -1, "j1", None)
    e0 = run(c1.get(current_version=1))  # trains step 0
    assert os.listdir(s.p("consumed")) == ["0"]
    s.commit_publish(2, 0, "j1", None)
    run(c1.get(current_version=2))  # step 1
    write_ckpt(ckpt, 1, sample_index=0)
    s.commit_publish(3, 1, "j1", None)  # weights == checkpoint 1
    run(c1.get(current_version=3))  # step 2, never saved
    s.commit_publish(4, 2, "j1", None)  # weights after the lost step 2; job 1 dies here
    run(cell.put(group_for(10, version=4)))  # lost branch
    run(cell.put(group_for(11, version=3)))  # generated with checkpoint 1's weights: still valid

    os.environ["MILES_INITIAL_WEIGHT_VERSION"] = "4"
    try:
        c2 = consumer(root, ckpt)  # resumes from iteration 1
    finally:
        del os.environ["MILES_INITIAL_WEIGHT_VERSION"]
    # job 1 pruned consumed/0 and /1 itself once iteration 1 landed
    assert c2._reload_stats["returned_lost_steps"] == 1 and c2._reload_stats["pruned_consumed_dirs"] == 0, c2._reload_stats
    assert c2._base == 4 and c2._valid == {0, 1, 2, 3}, (c2._base, c2._valid)
    # step-equivalent versions: P3 carries checkpoint 1 like this job's P5; base weights are two steps behind it
    assert (c2._remap(0), c2._remap(1), c2._remap(3), c2._remap(6)) == (3, 3, 5, 6)
    run(c2.ingest_once())
    assert c2._metric_lost_branch == 1 and os.listdir(s.p("dropped", "lost_branch")) == ["g0000000010.pt"]
    trained = set()
    s.commit_publish(5, 1, "j2", 1)  # load push of checkpoint 1
    while c2._buffer:
        e = run(c2.get(current_version=5))
        trained.add(e.group[0].group_index)
    assert os.listdir(s.p("consumed")) == ["2"], os.listdir(s.p("consumed"))  # P5 trains step 2
    assert 10 not in trained and 11 in trained and e0.group[0].group_index in range(6)
    assert len(trained) == 5, trained  # 3 never consumed + 1 returned from lost step 2 + gidx 11
    assert s.lineage(1) == {0, 1, 2, 3, 5}


def test_consumer_poll_picks_up_new_groups():
    root, ckpt = tempfile.mkdtemp(), tempfile.mkdtemp()
    heartbeat(root, "a")
    env(root, POOL_POLL_S=0.2)
    c = consumer(root, ckpt)
    cell = cell_buffer(root, "a")
    PoolStore(root).commit_publish(1, -1, "j1", None)

    async def scenario():
        poll = asyncio.create_task(c.poll_loop())
        getter = asyncio.create_task(c.get(current_version=1))
        await asyncio.sleep(0.5)
        assert not getter.done()
        await cell.put(group_for(7, version=0))
        e = await asyncio.wait_for(getter, timeout=5)
        poll.cancel()
        return e

    e = run(scenario())
    assert e.group[0].group_index == 7
    assert PoolStore(root).trainer_alive()


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t0 = time.time()
        t()
        print(f"PASS {t.__name__} {time.time() - t0:.2f}s", flush=True)
    print(f"{len(tests)}/{len(tests)} passed")
