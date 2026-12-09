"""Offline tests for flydsl_rl.pool.durable_buffer (CPU only; run inside the miles image).

python3 test_durable_buffer.py   # exits non-zero on the first failure
"""

import asyncio
import multiprocessing as mp
import os
import shutil
import sys
import tempfile
from argparse import Namespace

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "..")))  # examples/hip_cc

from flydsl_rl.pool import durable_buffer as db  # noqa: E402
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


def test_lost_branch_dropped():
    ckpt = tempfile.mkdtemp()
    write_ckpt(ckpt, 2, sample_index=0)
    buf = new_buffer(ckpt)
    run(buf.put(make_group(8, version=1)))  # indices 8..11
    run(buf.put(make_group(20, version=1)))  # indices 20..23
    write_ckpt(ckpt, 2, sample_index=12)  # restored sampler drew only indices < 12
    buf2 = new_buffer(ckpt)
    assert buf2._reload_stats["carried"] == 1 and buf2._reload_stats["dropped_lost_branch"] == 1
    assert len(files(ckpt, os.path.join("dropped", "lost_branch"))) == 1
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


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"all {len(tests)} durable buffer tests passed")
