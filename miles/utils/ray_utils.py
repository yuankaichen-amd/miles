import time

import ray
from ray._common.constants import HEAD_NODE_RESOURCE_NAME
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy


class Box:
    def __init__(self, inner):
        self._inner = inner

    @property
    def inner(self):
        return self._inner


def compute_ray_pin_head_options():
    head_node_id = _get_head_node_id()
    return {
        "scheduling_strategy": NodeAffinitySchedulingStrategy(
            node_id=head_node_id,
            soft=False,
        )
    }


def compute_ray_pin_ip_options(node_ip: str):
    return {"scheduling_strategy": NodeAffinitySchedulingStrategy(node_id=node_id_of_ip(node_ip), soft=False)}


def node_id_of_ip(node_ip: str) -> str:
    for node in ray.nodes():
        if node["Alive"] and node["NodeManagerAddress"] == node_ip:
            return node["NodeID"]
    raise RuntimeError(f"Could not find a live Ray node with IP {node_ip}")


@ray.remote(num_cpus=0)
def _fetch_local(refs: list[ray.ObjectRef]) -> float:
    start = time.perf_counter()
    ray.wait(refs, num_returns=len(refs), timeout=None, fetch_local=True)
    return time.perf_counter() - start


def prefetch_to_node(refs: list[ray.ObjectRef], node_id: str) -> ray.ObjectRef:
    """Pull copies of `refs` into `node_id`'s object store without reading them; returns the pull's seconds.

    The copies are secondary: Ray evicts them only under object store pressure or once the owner frees the objects.
    """
    # nested in a list so the task itself does not resolve (and deserialize) them
    return _fetch_local.options(
        scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=node_id, soft=False)
    ).remote(refs)


def _get_head_node_id() -> str:
    for node in ray.nodes():
        if node["Alive"] and HEAD_NODE_RESOURCE_NAME in node["Resources"]:
            return node["NodeID"]
    raise RuntimeError("Could not find a head node in the Ray cluster")
