"""Offline tests for flydsl_rl.pool.durable_buffer (CPU only; run inside the miles image).

python3 test_durable_buffer.py   # exits non-zero on the first failure
"""

import asyncio
import copy
import multiprocessing as mp
import os
import random
import shutil
import sys
import tempfile
from argparse import Namespace

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "..")))  # examples/hip_cc

from flydsl_rl.pool import durable_buffer as db  # noqa: E402
from miles.rollout.data_source import RolloutDataSource  # noqa: E402
from miles.rollout.fully_async_data_buffer import DataBufferConstructorInput, DataBufferInput  # noqa: E402
from miles.utils.types import Sample, WeightVersionSpan, WeightVersionsPerCall  # noqa: E402

N = 4  # samples per group


def make_args(ckpt):
    return Namespace(
        save=ckpt,
        load=ckpt,
        rollout_batch_size=4,
        n_samples_per_prompt=N,
        async_data_buffer_capacity_factor=8.0,
        dynamic_sampling_filter_path=None,
        max_weight_staleness=None,
        reward_key=None,
        rollout_global_dataset=True,
    )


def make_group(first_index, version, reward_base=0.0, routed=True):
    group = []
    for i in range(N):
        tokens = list(range(10 + i))
        s = Sample(
            index=first_index + i,
            group_index=first_index // N,
            tokens=tokens,
            response_length=5,
            reward=reward_base + i,
            label=f"task-{first_index // N}",
            status=Sample.Status.COMPLETED,
            metadata={"task_id": f"t{first_index // N}"},
        )
        s.rollout_log_probs = [-0.1 * j for j in range(5)]
        s.loss_mask = [1] * 5
        if routed:
            s.rollout_routed_experts = np.random.randint(0, 255, size=(len(tokens) - 1, 3, 2), dtype=np.int32)
        s.weight_versions = [WeightVersionsPerCall(spans=[WeightVersionSpan(str(version), 0, len(tokens))])]
        group.append(s)
    prompt_group = [Sample(index=first_index + i, group_index=first_index // N, prompt="p") for i in range(N)]
    return DataBufferInput(prompt_group=prompt_group, group=group)


def write_ckpt(ckpt, iteration, sample_index):
    os.makedirs(os.path.join(ckpt, "rollout"), exist_ok=True)
    with open(os.path.join(ckpt, "latest_checkpointed_iteration.txt"), "w") as f:
        f.write(str(iteration))
    torch.save({"sample_index": sample_index}, os.path.join(ckpt, f"rollout/global_dataset_state_dict_{iteration}.pt"))


def new_buffer(ckpt, unused=None):
    return db.DurableDataBuffer(
        DataBufferConstructorInput(args=make_args(ckpt), unused_handler_fn=unused or (lambda pg: None))
    )


class FakeDataset:
    def __init__(self, size):
        self.base = [Sample(prompt=f"p{k}", label=f"task-{k}", metadata={"task_id": f"t{k}"}) for k in range(size)]
        self.samples = list(self.base)

    def __len__(self):
        return len(self.samples)

    def shuffle(self, epoch_id):
        self.samples = list(self.base)
        random.Random(epoch_id).shuffle(self.samples)


def make_ds(ckpt, size):
    """A real RolloutDataSource (draw / save / load code paths) over an in-memory dataset."""
    ds = RolloutDataSource.__new__(RolloutDataSource)
    ds.args = Namespace(
        **vars(make_args(ckpt)),
        rollout_shuffle=True,
        custom_async_data_buffer_path="flydsl_rl.pool.durable_buffer.DurableDataBuffer",
    )
    ds.epoch_id = ds.sample_group_index = ds.sample_index = ds.sample_offset = 0
    ds.metadata = {}
    ds.dataset = FakeDataset(size)
    return ds


def complete(prompt_group, version):
    """Finish a drawn group as a rollout would: same identity fields, generated tokens, a weight version."""
    group = []
    for i, p in enumerate(prompt_group):
        s = copy.deepcopy(p)
        s.tokens = list(range(10 + i))
        s.response_length = 5
        s.reward = float(i)
        s.status = Sample.Status.COMPLETED
        s.rollout_log_probs = [-0.1] * 5
        s.loss_mask = [1] * 5
        s.weight_versions = [WeightVersionsPerCall(spans=[WeightVersionSpan(str(version), 0, len(s.tokens))])]
        group.append(s)
    return DataBufferInput(prompt_group=[copy.deepcopy(p) for p in prompt_group], group=group)


def key(entry_or_group):
    group = entry_or_group.group if isinstance(entry_or_group, DataBufferInput) else entry_or_group
    return (group[0].metadata["epoch"], group[0].metadata["task_id"])


class Chunk:
    """One trainer process: restore the sampler and the durable buffer from the latest checkpoint, then draw,
    roll out, train and save like the fully-async loop does."""

    def __init__(self, ckpt, size):
        self.ckpt = ckpt
        self.K = db._latest_iteration(ckpt)
        self.ds = make_ds(ckpt, size)
        self.ds.load(self.K)
        self.advanced = db.advance_past_carried(self.ds, self.K)
        self.recycled = []
        self.buf = new_buffer(ckpt, unused=self.recycled.append)
        self.carried = {key(e): e.group[0].index for e in self.buf._buffer}
        self.fresh = []  # (key, first index) of every group the sampler drew in this process
        self.completed = []
        self.trained = {}  # rollout_id -> [(key, first index, carried?)]

    def draw(self):
        if self.recycled:
            return self.recycled.pop(0)
        [g] = self.ds.get_samples(1)
        for s in g:
            s.metadata = dict(s.metadata, epoch=self.ds.epoch_id)
        self.fresh.append((key(g), g[0].index))
        return g

    def produce(self, n_done, version, in_flight=1):
        for _ in range(n_done):
            entry = complete(self.draw(), version)
            self.completed.append(key(entry))
            run(self.buf.put(entry))
        for _ in range(in_flight):
            self.draw()  # killed before it finishes

    def step(self, j):
        batch = []
        for _ in range(4):
            # get() would wait for a producer if every buffered group were stale; top up instead.
            oldest = self.buf._carried_global_oldest
            if not any(self.K + j - oldest.get(id(e), self.K + j) <= 4 for e in self.buf._buffer):
                self.produce(1, version=j - 1, in_flight=0)
            batch.append(run(self.buf.get(current_version=j)))
        self.trained[self.K + j] = [(key(e), e.group[0].index, key(e) in self.carried) for e in batch]
        return self.buf.get_metrics()

    def save(self, it, *, crash_before_latest=False):
        self.ds.save(it)
        if not crash_before_latest:
            with open(os.path.join(self.ckpt, "latest_checkpointed_iteration.txt"), "w") as f:
                f.write(str(it))


def init_run(ckpt, size):
    ds = make_ds(ckpt, size)
    ds.save(0)
    with open(os.path.join(ckpt, "latest_checkpointed_iteration.txt"), "w") as f:
        f.write("0")


def files(ckpt, sub):
    root = os.path.join(ckpt, "durable_buffer", sub)
    out = []
    for dirpath, _, names in os.walk(root):
        out += [os.path.join(os.path.relpath(dirpath, root), n) for n in names if n.endswith(".pt")]
    return sorted(out)


def run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


# ---------------------------------------------------------------------------- tests


def test_roundtrip_and_carry():
    ckpt = tempfile.mkdtemp()
    write_ckpt(ckpt, 9, sample_index=100)  # chunk 1 resumed from iteration 9 -> start_rollout_id 10, offset 9
    buf = new_buffer(ckpt)
    groups = [make_group(40 + N * k, version=1, reward_base=k) for k in range(3)]
    for g in groups:
        run(buf.put(g))
    assert len(files(ckpt, "groups")) == 3
    on_disk = torch.load(os.path.join(ckpt, "durable_buffer", "groups", files(ckpt, "groups")[0]), weights_only=False)
    assert on_disk["group"][0]["rollout_routed_experts"].dtype == np.uint16, "routed experts stored as uint16"
    run(buf.get(current_version=1))  # consumed by rollout 10
    consumed = files(ckpt, "consumed")
    assert len(consumed) == 1 and consumed[0].split(os.sep)[0] == "10", consumed

    # chunk 1 saves iteration 12 and dies; chunk 2 resumes from 12 (offset 12)
    write_ckpt(ckpt, 12, sample_index=200)
    buf2 = new_buffer(ckpt)
    assert buf2._reload_stats["carried"] == 2, buf2._reload_stats
    assert buf2._reload_stats["dropped_lost_branch"] == 0
    a = run(buf2.get(current_version=1))
    b = run(buf2.get(current_version=1))
    orig = {g.group[0].index: g for g in groups}
    for e in (a, b):
        o = orig[e.group[0].index]
        for s, t in zip(e.group, o.group):
            assert s.tokens == t.tokens and s.reward == t.reward and s.rollout_log_probs == t.rollout_log_probs
            assert np.array_equal(s.rollout_routed_experts, t.rollout_routed_experts)
            assert s.rollout_routed_experts.dtype == t.rollout_routed_experts.dtype
            # written at global 9+1=10, read with offset 12 -> local -2 -> clamped to 0
            assert [sp.version for sp in s.all_weight_version_spans] == ["0"]
    assert len(files(ckpt, "groups")) == 0
    shutil.rmtree(ckpt)


def test_lost_steps_returned_and_saved_pruned():
    ckpt = tempfile.mkdtemp()
    write_ckpt(ckpt, 4, sample_index=1000)
    buf = new_buffer(ckpt)
    for k in range(4):
        run(buf.put(make_group(N * k, version=1)))
    run(buf.get(current_version=1))  # rollout 5
    run(buf.get(current_version=2))  # rollout 6
    run(buf.get(current_version=3))  # rollout 7
    assert sorted(os.listdir(os.path.join(ckpt, "durable_buffer", "consumed"))) == ["5", "6", "7"]
    # saved through 5, then lost 6 and 7
    write_ckpt(ckpt, 5, sample_index=1000)
    buf2 = new_buffer(ckpt)
    st = buf2._reload_stats
    assert st["pruned_consumed_dirs"] == 1 and st["returned_lost_steps"] == 2, st
    assert st["carried"] == 3, st  # 2 returned + 1 never consumed
    assert os.listdir(os.path.join(ckpt, "durable_buffer", "consumed")) == []
    shutil.rmtree(ckpt)


def test_lost_branch_dropped_when_carry_off():
    ckpt = tempfile.mkdtemp()
    os.environ["MILES_DURABLE_CARRY"] = "0"
    try:
        write_ckpt(ckpt, 2, sample_index=0)
        buf = new_buffer(ckpt)
        run(buf.put(make_group(8, version=1)))  # indices 8..11
        run(buf.put(make_group(20, version=1)))  # indices 20..23
        write_ckpt(ckpt, 2, sample_index=12)  # restored sampler drew only indices < 12
        buf2 = new_buffer(ckpt)
        assert buf2._reload_stats["carried"] == 1 and buf2._reload_stats["dropped_lost_branch"] == 1
        assert len(files(ckpt, os.path.join("dropped", "lost_branch"))) == 1
        ds = make_ds(ckpt, 100)
        ds.load(2)
        assert db.advance_past_carried(ds, 2) == 0 and ds.sample_index == 12
    finally:
        del os.environ["MILES_DURABLE_CARRY"]
    shutil.rmtree(ckpt)


def test_post_save_group_carried():
    ckpt = tempfile.mkdtemp()
    write_ckpt(ckpt, 2, sample_index=0)
    buf = new_buffer(ckpt)
    run(buf.put(make_group(8, version=1)))  # indices 8..11
    run(buf.put(make_group(20, version=1)))  # indices 20..23: drawn after the save below
    write_ckpt(ckpt, 2, sample_index=12)
    buf2 = new_buffer(ckpt)
    st = buf2._reload_stats
    assert st["carried"] == 2 and st["carried_post_save"] == 1 and st["dropped_lost_branch"] == 0, st
    shutil.rmtree(ckpt)


def test_carried_staleness_bound():
    ckpt = tempfile.mkdtemp()
    os.environ["MILES_DURABLE_MAX_STALENESS"] = "4"
    write_ckpt(ckpt, 0, sample_index=10_000)
    buf = new_buffer(ckpt)
    run(buf.put(make_group(0, version=1)))  # global 0+1 = 1
    run(buf.put(make_group(N, version=3)))  # global 3
    write_ckpt(ckpt, 3, sample_index=10_000)  # offset 3
    recycled = []
    buf2 = new_buffer(ckpt, unused=recycled.append)
    # current local 3 -> global 6: lag 5 for the first group (dropped), 3 for the second (kept)
    e = run(buf2.get(current_version=3))
    assert e.group[0].index == N, e.group[0].index
    assert len(recycled) == 1 and recycled[0][0].index == 0
    assert len(files(ckpt, os.path.join("dropped", "stale"))) == 1
    shutil.rmtree(ckpt)


def test_partial_write_ignored():
    ckpt = tempfile.mkdtemp()
    write_ckpt(ckpt, 1, sample_index=100)
    buf = new_buffer(ckpt)
    run(buf.put(make_group(0, version=1)))
    tmp = os.path.join(ckpt, "durable_buffer", "groups", "i0000000099-dead.pt.tmp.host.1")
    with open(tmp, "wb") as f:
        f.write(b"\x80\x04truncated")
    buf2 = new_buffer(ckpt)
    assert buf2._reload_stats["carried"] == 1
    assert not os.path.exists(tmp)
    shutil.rmtree(ckpt)


def _claim_worker(buf, gid, start, q):
    start.wait()
    q.put(buf._claim(gid, 7))


def test_claim_race_exactly_one_wins():
    ckpt = tempfile.mkdtemp()
    write_ckpt(ckpt, 1, sample_index=100)
    buf = new_buffer(ckpt)
    run(buf.put(make_group(0, version=1)))
    [gid_file] = files(ckpt, "groups")
    gid = gid_file[:-3]
    ctx = mp.get_context("fork")
    q = ctx.Queue()
    start = ctx.Event()
    procs = [ctx.Process(target=_claim_worker, args=(buf, gid, start, q)) for _ in range(8)]
    for p in procs:
        p.start()
    start.set()
    for p in procs:
        p.join()
    wins = [q.get() for _ in procs]
    assert sum(wins) == 1, wins
    shutil.rmtree(ckpt)


def test_never_trained_twice_across_restarts():
    """Each chunk trains 3 steps and saves only the first 2; groups of saved steps are never trained again."""
    ckpt = tempfile.mkdtemp()
    kept = []  # first sample index of every group trained by a step that was saved
    it = 0
    write_ckpt(ckpt, it, sample_index=10_000)
    nxt = 0
    for _ in range(4):
        buf = new_buffer(ckpt)
        for _ in range(5):
            run(buf.put(make_group(nxt, version=1)))
            nxt += N
        trained = [(it + v, run(buf.get(current_version=v)).group[0].index) for v in range(1, 4)]
        it += 2
        kept += [idx for r, idx in trained if r <= it]
        write_ckpt(ckpt, it, sample_index=10_000)
    assert len(kept) == 8 and len(kept) == len(set(kept)), kept
    shutil.rmtree(ckpt)


def test_save_kill_resume_carries_each_group_once():
    """Four chunks, each: train steps K+1..K+3, save K+2, killed during K+3 with groups finished and in flight. A
    final chunk drains what is left. The dataset (13 prompts) wraps several epochs."""
    ckpt = tempfile.mkdtemp()
    init_run(ckpt, 13)
    chunks = []
    for c in range(4):
        ch = Chunk(ckpt, 13)
        assert ch.K == 2 * c, ch.K
        if c:
            assert ch.advanced > 0 and ch.buf._reload_stats["carried_post_save"] > 0, (ch.advanced, ch.buf._reload_stats)
        assert ch.buf._reload_stats["dropped_lost_branch"] == 0
        ch.produce(6, version=0)
        for j in (1, 2, 3):
            m = ch.step(j)
            if j == 1 and len(ch.carried) >= 4:
                assert all(carried for *_, carried in ch.trained[ch.K + 1]), "carried groups train first"
                assert m["rollout/durable/carried_consumed"] == 4, m
                assert 0 <= m["rollout/durable/carried_lag_max"] <= 4, m
            ch.produce(3, version=j)
            if j == 2:
                ch.save(ch.K + 2)
        chunks.append(ch)

    final = Chunk(ckpt, 13)
    assert final.K == 8
    left = [run(final.buf.get(current_version=1)) for _ in range(len(final.buf._buffer))]
    final.save(9)

    for ch in chunks + [final]:
        fresh_keys = {k for k, _ in ch.fresh}
        assert not fresh_keys & set(ch.carried), "a carried prompt was drawn again"
        if ch.carried and ch.fresh:
            assert min(i for _, i in ch.fresh) > max(ch.carried.values()), "fresh indices collide with carried ones"

    saved = [(k, i) for ch in chunks for r, batch in ch.trained.items() if r <= ch.K + 2 for k, i, _ in batch]
    saved += [(key(e), e.group[0].index) for e in left]
    assert len(saved) == len(set(saved)), "a group was trained twice"
    assert len({k for k, _ in saved}) == len(saved), "a prompt was trained twice"
    assert len({i for _, i in saved}) == len(saved), "sample indices reused"

    completed = sum(len(ch.completed) for ch in chunks)
    dropped = len(files(ckpt, "dropped"))
    assert not files(ckpt, os.path.join("dropped", "lost_branch"))
    assert not files(ckpt, "groups"), files(ckpt, "groups")
    assert completed == len(saved) + dropped, (completed, len(saved), dropped)
    shutil.rmtree(ckpt)


def test_staleness_bound_at_reload_and_get():
    ckpt = tempfile.mkdtemp()
    os.environ["MILES_DURABLE_MAX_STALENESS"] = "2"
    try:
        init_run(ckpt, 50)
        ch = Chunk(ckpt, 50)  # K = 0: global version = local
        ch.produce(2, version=0, in_flight=0)
        ch.save(3)  # sampler state after the two version-0 draws
        ch.produce(2, version=2, in_flight=0)  # drawn after the save
        ch.produce(1, version=3, in_flight=0)
        v0 = {key(ch.buf._buffer[i]) for i in range(2)}

        ch2 = Chunk(ckpt, 50)  # first resumed step 4: lags 4, 4, 2, 2, 1
        st = ch2.buf._reload_stats
        assert st["dropped_stale"] == 2 and st["carried"] == 3 and st["carried_post_save"] == 3, st
        assert ch2.advanced == 3 and {key(pg) for pg in ch2.recycled} == v0
        run(ch2.buf.get(current_version=1))  # global 4: a version-2 group, lag 2
        e = run(ch2.buf.get(current_version=2))  # global 5: the other version-2 group has lag 3 -> dropped
        assert e.group[0].weight_versions[0].spans[0].version == "0"  # global 3 read at offset 3
        m = ch2.buf.get_metrics()
        assert m["rollout/durable/carried_consumed"] == 2 and m["rollout/durable/carried_lag_max"] == 2, m
        assert m["rollout/durable/carried_dropped_stale"] == 1, m
        assert len(files(ckpt, os.path.join("dropped", "stale"))) == 3
        recycled = {key(pg) for pg in ch2.recycled}
        assert len(recycled) == 3
        for _ in range(3):
            ch2.draw()
        assert not ch2.recycled
        for _ in range(20):
            ch2.draw()
        assert not {k for k, _ in ch2.fresh} & recycled, "a recycled prompt was also drawn fresh"
    finally:
        os.environ["MILES_DURABLE_MAX_STALENESS"] = "4"
    shutil.rmtree(ckpt)


def test_crash_mid_save():
    """Killed while saving iteration 2: its data-source state is on disk but latest_checkpointed_iteration still says
    0, and one group file is half-written. The resume treats steps 1-2 as lost."""
    ckpt = tempfile.mkdtemp()
    init_run(ckpt, 50)
    ch = Chunk(ckpt, 50)
    ch.produce(6, version=0)  # slots 0-5 done, 6 in flight
    ch.step(1)
    ch.produce(3, version=1)  # slots 7-9 done, 10 in flight
    ch.step(2)
    ch.save(2, crash_before_latest=True)
    ch.produce(2, version=2)  # slots 11-12 done, 13 in flight
    tmp = os.path.join(ckpt, "durable_buffer", "groups", "i0000000056-dead.pt.tmp.host.1")
    with open(tmp, "wb") as f:
        f.write(b"\x80\x04truncated")

    ch2 = Chunk(ckpt, 50)
    st = ch2.buf._reload_stats
    assert ch2.K == 0 and st["returned_lost_steps"] == 8 and st["carried"] == 11 and st["carried_post_save"] == 11, st
    assert not os.path.exists(tmp)
    assert ch2.advanced == 13 and ch2.ds.sample_index == 13 * N, (ch2.advanced, ch2.ds.sample_index)
    got = [run(ch2.buf.get(current_version=1 + k // 4)) for k in range(11)]
    assert sorted(key(e) for e in got) == sorted(ch.completed)
    ch2.produce(1, version=3, in_flight=0)
    assert ch2.fresh[0][1] == 13 * N and ch2.fresh[0][0] not in {key(e) for e in got}
    shutil.rmtree(ckpt)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"all {len(tests)} durable buffer tests passed")
