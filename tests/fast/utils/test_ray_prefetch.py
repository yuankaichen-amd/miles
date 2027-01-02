import time

import numpy as np
import pytest
import ray
import torch
from ray.cluster_utils import Cluster
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

from miles.utils.ray_utils import prefetch_to_node


@pytest.fixture
def two_node_cluster():
    cluster = Cluster(initialize_head=True, head_node_args={"num_cpus": 1, "object_store_memory": 200 * 1024**2})
    trainer = cluster.add_node(num_cpus=1, object_store_memory=200 * 1024**2)
    ray.init(address=cluster.address)
    cluster.wait_for_nodes()
    yield trainer.node_id
    ray.shutdown()
    cluster.shutdown()


def _node_ids_holding(ref: ray.ObjectRef) -> set[str]:
    return set(ray.experimental.get_object_locations([ref])[ref]["node_ids"])


def test_prefetch_copies_the_batch_to_the_node_and_it_stays_there_until_read(two_node_cluster):
    trainer_node = two_node_cluster
    batch = {
        "tokens": [torch.arange(4096, dtype=torch.int32) * (i + 1) for i in range(8)],
        "rewards": np.linspace(0, 1, 64, dtype=np.float32),
        "routed_experts": np.random.default_rng(0).integers(0, 512, size=(4 * 1024 * 1024,), dtype=np.int32),
    }
    ref = ray.put(batch)
    assert trainer_node not in _node_ids_holding(ref)

    seconds = ray.get(prefetch_to_node([ref], trainer_node))

    assert seconds >= 0
    assert trainer_node in _node_ids_holding(ref)
    time.sleep(2)
    assert trainer_node in _node_ids_holding(ref)

    @ray.remote(num_cpus=0)
    def read_on_trainer(refs):
        return ray.get(refs[0])

    read = ray.get(
        read_on_trainer.options(scheduling_strategy=NodeAffinitySchedulingStrategy(trainer_node, soft=False)).remote(
            [ref]
        )
    )
    assert all(torch.equal(a, b) for a, b in zip(read["tokens"], batch["tokens"], strict=True))
    assert np.array_equal(read["rewards"], batch["rewards"])
    assert np.array_equal(read["routed_experts"], batch["routed_experts"])
