"""GPU time per model part for one training step, from CUDA event pairs (MILES_GPU_TIMING=1; probes only).

MILES_GPU_TIMING_ROLLOUT picks the rollout (default 1) and MILES_GPU_TIMING_RANKS the global ranks (default 0).
Each part is timed in the forward, in the recompute forward that runs inside the backward, and in the backward
(between the gradient hooks of its outputs and of its inputs). A sampler thread reads the GPU's busy percentage and
charges each sample to the innermost part the CPU is in, so idle time is approximate and CPU-attributed.
`Tensor.item` calls are counted with their CPU wait and call sites. Part times nest (the all-to-all runs inside the
MoE layer), so they do not add up to the step.
"""

import collections
import logging
import os
import threading
import time
import traceback

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

_CLASS_PARTS = (
    ("gdn", ("LinearAttention", "GatedDelta")),
    ("attention", ("SelfAttention",)),
    ("experts", ("GroupedMLP", "SequentialMLP", "TEGroupedMLP")),
    ("shared_experts", ("SharedExpertMLP",)),
    ("router", ("TopKRouter",)),
)


def enabled_for(rollout_id: int) -> bool:
    if os.environ.get("MILES_GPU_TIMING") != "1":
        return False
    ranks = {int(r) for r in os.environ.get("MILES_GPU_TIMING_RANKS", "0").split(",")}
    return rollout_id == int(os.environ.get("MILES_GPU_TIMING_ROLLOUT", "1")) and dist.get_rank() in ranks


def _in_backward() -> bool:
    return torch._C._current_graph_task_id() != -1


class _Timing:
    def __init__(self):
        self.pairs = collections.defaultdict(list)  # (part, phase) -> [(start, end)]
        self.cpu = collections.defaultdict(float)
        self.stack: list[str] = []
        self.samples = collections.defaultdict(list)
        self.items = collections.Counter()
        self.item_wait = collections.defaultdict(float)
        self.undo = []
        self.stop_sampler = threading.Event()

    def event(self):
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        return e

    def _tensors(self, x):
        if torch.is_tensor(x):
            return [x] if x.requires_grad else []
        if isinstance(x, (tuple, list)):
            return [t for v in x for t in self._tensors(v)]
        if isinstance(x, dict):
            return [t for v in x.values() for t in self._tensors(v)]
        return []

    def _backward_hooks(self, part, inputs, outputs):
        outs, ins = self._tensors(outputs), self._tensors(inputs)
        if not outs or not ins:
            return
        state = {}

        def on_out_grad(grad):
            if "start" not in state:
                state["start"] = self.event()
            return grad

        def on_in_grad(grad):
            if "start" in state and "end" not in state:
                state["end"] = self.event()
                self.pairs[(part, "backward")].append((state["start"], state["end"]))
            return grad

        outs[0].register_hook(on_out_grad)
        ins[0].register_hook(on_in_grad)

    def enter(self, part):
        phase = "recompute" if _in_backward() else "forward"
        self.stack.append(part)
        return phase, self.event(), time.perf_counter()

    def exit(self, part, token, inputs, outputs):
        phase, start, t0 = token
        self.pairs[(part, phase)].append((start, self.event()))
        self.cpu[(part, phase)] += time.perf_counter() - t0
        self.stack.pop()
        if phase == "forward" and torch.is_grad_enabled():
            self._backward_hooks(part, inputs, outputs)

    def wrap_module(self, module, part):
        tokens = []

        def pre(mod, args):
            tokens.append(self.enter(part))

        def post(mod, args, output):
            self.exit(part, tokens.pop(), args, output)

        self.undo += [module.register_forward_pre_hook(pre).remove, module.register_forward_hook(post).remove]

    def wrap_method(self, owner, name, part):
        original = getattr(owner, name)

        def wrapped(*args, **kwargs):
            token = self.enter(part)
            out = original(*args, **kwargs)
            self.exit(part, token, (args, kwargs), out)
            return out

        setattr(owner, name, wrapped)
        self.undo.append(lambda: setattr(owner, name, original))

    def wrap_item(self):
        original = torch.Tensor.item

        def item(t):
            t0 = time.perf_counter()
            out = original(t)
            site = next(
                (f"{f.filename.rsplit('/', 2)[-1]}:{f.lineno} {f.name}" for f in reversed(traceback.extract_stack(limit=8)[:-1])
                 if "/torch/" not in f.filename),
                "?",
            )
            self.items[site] += 1
            self.item_wait[site] += time.perf_counter() - t0
            return out

        torch.Tensor.item = item
        self.undo.append(lambda: setattr(torch.Tensor, "item", original))

    def sampler(self):
        device = torch.cuda.current_device()
        while not self.stop_sampler.is_set():
            try:
                busy = torch.cuda.utilization(device)
            except Exception:
                return
            self.samples[self.stack[-1] if self.stack else "outside parts"].append(busy)
            time.sleep(0.02)


_active: _Timing | None = None


def start(model) -> None:
    global _active
    timing = _active = _Timing()
    for chunk in model:
        for name, module in chunk.named_modules():
            cls = type(module).__name__
            part = next((p for p, keys in _CLASS_PARTS if any(k in cls for k in keys)), None)
            if part is None and name.endswith("output_layer"):
                part = "logits"
            if part is not None:
                timing.wrap_module(module, part)
    from megatron.core.pipeline_parallel import p2p_communication
    from megatron.core.transformer.moe import token_dispatcher

    for cls in vars(token_dispatcher).values():
        if isinstance(cls, type) and issubclass(cls, token_dispatcher.MoETokenDispatcher):
            for name, part in (("token_dispatch", "all_to_all_dispatch"), ("token_combine", "all_to_all_combine")):
                if name in vars(cls):
                    timing.wrap_method(cls, name, part)
    for name in vars(p2p_communication.P2PCommunicator):
        if name.startswith(("send_", "recv_")):
            timing.wrap_method(p2p_communication.P2PCommunicator, name, "pipeline_p2p")
    for name in ("all_reduce", "all_gather_into_tensor", "reduce_scatter_tensor", "_all_gather_base", "broadcast"):
        if hasattr(dist, name):
            timing.wrap_method(dist, name, f"collective_{name.strip('_')}")
    timing.wrap_item()
    timing.step = (timing.event(), time.perf_counter())
    threading.Thread(target=timing.sampler, daemon=True).start()


def stop_and_report(rollout_id: int) -> None:
    global _active
    timing, _active = _active, None
    if timing is None:
        return
    end = timing.event()
    timing.stop_sampler.set()
    for undo in reversed(timing.undo):
        undo()
    torch.cuda.synchronize()
    start_event, t0 = timing.step
    step_gpu = start_event.elapsed_time(end) / 1e3
    lines = [f"gpu timing rollout={rollout_id} rank={dist.get_rank()} step_gpu_s={step_gpu:.1f} "
             f"step_cpu_s={time.perf_counter() - t0:.1f}"]
    for (part, phase), pairs in sorted(timing.pairs.items()):
        gpu = sum(s.elapsed_time(e) for s, e in pairs) / 1e3
        lines.append(f"  part={part} phase={phase} calls={len(pairs)} gpu_s={gpu:.2f} cpu_s={timing.cpu[(part, phase)]:.2f}")
    all_samples = [b for v in timing.samples.values() for b in v]
    if all_samples:
        lines.append(f"  gpu_busy_pct_mean={sum(all_samples) / len(all_samples):.1f} samples={len(all_samples)}")
        for part, v in sorted(timing.samples.items(), key=lambda kv: -len(kv[1])):
            lines.append(f"  busy part={part} samples={len(v)} busy_pct={sum(v) / len(v):.1f}")
    lines.append(f"  item_calls={sum(timing.items.values())} item_cpu_wait_s={sum(timing.item_wait.values()):.1f}")
    for site, n in timing.items.most_common(12):
        lines.append(f"  item site={site} calls={n} cpu_wait_s={timing.item_wait[site]:.2f}")
    logger.info("\n".join(lines))
