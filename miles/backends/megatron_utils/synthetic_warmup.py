"""One training step's passes on a synthetic batch at init, with no optimizer step (MILES_SYNTHETIC_WARMUP=1).

Rollout 0 otherwise pays the first-step costs (kernel autotuning per shape, allocator growth, lazily created
communicators) inside the timed window. The batch is shaped like a real one: the rollout batch's sample count,
SWE-shaped lengths around MILES_SYNTHETIC_WARMUP_MEAN_LEN (a 7.6K prompt and about 30K tokens a sample), and, under rollout routing replay, balanced random routing rows.
Weights, optimizer state, the scheduler's step count, the weight version, the RNG states and the timers are
checked or restored afterwards, so rollout 0 trains exactly as it would have without the warm-up.
"""

import logging
import os
import time

import numpy as np
import torch
import torch.distributed as dist

from miles.backends.megatron_utils import model as megatron_model
from miles.backends.megatron_utils.initialize import RandomState
from miles.backends.megatron_utils.optimizer_utils import non_stub_optimizers
from miles.backends.training_utils.data.rollout import get_data_iterator, get_num_rollouts, prepare_rollout_data
from miles.backends.training_utils.loss.objective import compute_advantages_and_returns
from miles.backends.training_utils.model_companion import ModelCompanionWeightVersionUtils
from miles.backends.training_utils.replay.data import attach_replay_data, stream_blocks
from miles.ray.rollout.train_data_conversion import process_rollout_data_shard, split_train_data_by_dp_scheduled_raw
from miles.backends.training_utils.parallel import get_parallel_state
from miles.utils.replay_base import all_replay_managers, routing_replay_manager
from miles.utils.timer import Timer

logger = logging.getLogger(__name__)

_CHUNK = 1 << 26


def synthetic_batch(args, seed: int = 1234) -> dict:
    rng = np.random.default_rng(seed)
    n = int(os.environ.get("MILES_SYNTHETIC_WARMUP_SAMPLES", args.global_batch_size))
    mean_len = float(os.environ.get("MILES_SYNTHETIC_WARMUP_MEAN_LEN", 30000))
    max_len = int(os.environ.get("MILES_SYNTHETIC_WARMUP_MAX_LEN", 64600))
    lengths = np.clip(rng.normal(mean_len, 0.2 * mean_len, n), 8000, max_len).astype(int).tolist()
    prompt_lengths = [min(7600, length // 2) for length in lengths]
    response_lengths = [length - p for length, p in zip(lengths, prompt_lengths, strict=True)]
    vocab = args.backend.vocab_size
    data = {
        "tokens": [rng.integers(1000, vocab, length) for length in lengths],
        "response_lengths": response_lengths,
        "loss_masks": [np.ones(r, dtype=np.int32) for r in response_lengths],
        "rollout_mask_sums": list(response_lengths),
        "rollout_log_probs": [torch.full((r,), -0.5, dtype=torch.float32) for r in response_lengths],
        "rewards": [float(i % 2) for i in range(n)],
        "raw_reward": [float(i % 2) for i in range(n)],
        "truncated": [0] * n,
        "sample_indices": list(range(n)),
        "rollout_ids": list(range(n)),
    }
    if args.use_rollout_routing_replay:
        num_experts, topk = args.backend.num_experts, args.backend.moe_router_topk
        stride = num_experts // topk
        offsets = np.arange(topk, dtype=np.int32) * stride
        data["rollout_routed_experts"] = [
            ((rng.integers(0, num_experts, (length - 1, args.backend.num_layers, 1), dtype=np.int32) + offsets)
             % num_experts).astype(np.int16)
            for length in lengths
        ]
    return data


def _optimizer_tensors(optimizer):
    tensors, scalars = [], []
    for sub in non_stub_optimizers(optimizer):
        inner = sub.optimizer
        for group in inner.param_groups:
            tensors += [p for p in group["params"]]
        for state in inner.state.values():
            for key, value in sorted(state.items()):
                (tensors if torch.is_tensor(value) else scalars).append(value if torch.is_tensor(value) else (key, value))
    return tensors, scalars


@torch.no_grad()
def _state_fingerprint(model, optimizer, opt_param_scheduler) -> tuple[torch.Tensor, tuple]:
    """Exact float64 sums and sums of squares of every weight and optimizer tensor, plus the scalar state."""
    tensors = [p for chunk in model for p in chunk.parameters()]
    opt_tensors, opt_scalars = _optimizer_tensors(optimizer)
    sums = torch.zeros(4, dtype=torch.float64, device=torch.cuda.current_device())
    for i, group in enumerate((tensors, opt_tensors)):
        for t in group:
            flat = t.detach().reshape(-1)
            for start in range(0, flat.numel(), _CHUNK):
                chunk = flat[start : start + _CHUNK].to(device=sums.device, dtype=torch.float64)
                sums[2 * i] += chunk.sum()
                sums[2 * i + 1] += chunk.square().sum()
    scalars = (
        tuple(opt_scalars),
        getattr(opt_param_scheduler, "num_steps", None),  # config-access-exempt: scheduler attribute, not config
        ModelCompanionWeightVersionUtils.weight_version(model),
    )
    return sums, scalars


def _rng_equal(a: RandomState, b: RandomState) -> bool:
    def eq(x, y):
        if torch.is_tensor(x):
            return torch.is_tensor(y) and torch.equal(x.cpu(), y.cpu())
        if isinstance(x, dict):
            return isinstance(y, dict) and x.keys() == y.keys() and all(eq(x[k], y[k]) for k in x)
        if isinstance(x, (tuple, list)):
            return isinstance(y, (tuple, list)) and len(x) == len(y) and all(eq(u, v) for u, v in zip(x, y))
        if isinstance(x, np.ndarray):
            return isinstance(y, np.ndarray) and np.array_equal(x, y)
        return x == y

    return eq(a.python, b.python) and eq(a.numpy, b.numpy) and eq(a.megatron, b.megatron)


def run_synthetic_warmup(actor) -> None:
    args, model = actor.args, actor.model
    start = time.monotonic()
    timers = dict(Timer().timers)
    seq_lens = getattr(Timer(), "seq_lens", None)  # config-access-exempt: timer attribute, not config
    rng_before = RandomState.capture()
    sums_before, scalars_before = _state_fingerprint(model, actor.optimizer, actor.opt_param_scheduler)

    shards = split_train_data_by_dp_scheduled_raw(
        args, synthetic_batch(args), train_parallel_config=actor.train_parallel_config
    )
    rollout_data = process_rollout_data_shard(args, shards[get_parallel_state().effective_dp.rank])
    del shards
    rollout_data = prepare_rollout_data(args, rollout_data, token_space_processor=actor.token_space_processor)
    t_data = time.monotonic()

    data_iterator, num_microbatches = get_data_iterator(args, model, rollout_data)
    try:
        for m in all_replay_managers:
            if actor._use_rollout_replay(m):
                attach_replay_data(
                    m,
                    args=args,
                    data_iterator=data_iterator,
                    num_microbatches=num_microbatches,
                    rollout_data=rollout_data,
                    output_store=actor.output_store,
                    sequence_first=m is routing_replay_manager,
                    blocks=stream_blocks(m.replays),
                )
        if args.compute_advantages_and_returns:
            compute_advantages_and_returns(args, rollout_data)
        num_rollouts = get_num_rollouts(args, rollout_data, len(num_microbatches))
        actor._set_replay_stage("replay_backward")

        for iterator in data_iterator:
            iterator.reset()
        for chunk in model:
            chunk.train()
        config = megatron_model.setup_train_iteration_config(args, model, None, True)
        param_sync_func = None
        if megatron_model.should_disable_forward_pre_hook(args):
            megatron_model.disable_forward_pre_hook(model, param_sync=False)
            param_sync_func, config.param_sync_func = config.param_sync_func, None
        for step_id in range(len(num_microbatches)):
            megatron_model.train_one_step(
                args,
                -1,
                step_id,
                data_iterator,
                model,
                None,
                None,
                num_microbatches[step_id],
                num_rollouts[step_id],
                witness_info=None,
                attempt=0,
            )
            if step_id == 0 and megatron_model.should_disable_forward_pre_hook(args):
                megatron_model.enable_forward_pre_hook(model)
                config.param_sync_func = param_sync_func
        torch.cuda.synchronize()
    finally:
        actor._clear_replays()
    t_train = time.monotonic()

    try:
        from megatron.core.transformer.moe.moe_utils import clear_aux_losses_tracker

        clear_aux_losses_tracker()
    except ImportError:
        pass
    del rollout_data, data_iterator

    rng_changed = not _rng_equal(rng_before, RandomState.capture())
    rng_before.restore()
    rng_restored = _rng_equal(rng_before, RandomState.capture())
    Timer().timers = timers
    if seq_lens is not None:
        Timer().seq_lens = seq_lens

    sums_after, scalars_after = _state_fingerprint(model, actor.optimizer, actor.opt_param_scheduler)
    same = torch.tensor(
        [int(torch.equal(sums_before, sums_after) and scalars_before == scalars_after and rng_restored)],
        device=sums_after.device,
    )
    dist.all_reduce(same, op=dist.ReduceOp.MIN)
    logger.info(
        f"synthetic warm-up rank={dist.get_rank()} microbatches={sum(num_microbatches)} "
        f"data={t_data - start:.1f}s train={t_train - t_data:.1f}s total={time.monotonic() - start:.1f}s "
        f"weights_sum={sums_after[0].item():.6e} optimizer_sum={sums_after[2].item():.6e} "
        f"weights_equal={torch.equal(sums_before[:2], sums_after[:2])} "
        f"optimizer_equal={torch.equal(sums_before[2:], sums_after[2:])} "
        f"scalars_equal={scalars_before == scalars_after} weight_version={scalars_after[2]} "
        f"scheduler_steps={scalars_after[1]} rng_changed_by_passes={rng_changed} rng_restored={rng_restored} "
        f"all_ranks_unchanged={bool(same.item())}"
    )
    if not same.item():
        raise RuntimeError("synthetic warm-up changed the training state; see the per-rank warm-up lines")
