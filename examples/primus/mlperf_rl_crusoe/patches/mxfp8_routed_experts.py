"""Routed MoE experts in MXFP8 (E4M3, one UE8M0 scale per 32 values) from BF16 weights, on gfx950 with aiter.

patches/sglang_mxfp8_experts.py copies this file to sglang/srt/layers/quantization/ and selects the method when
SGLANG_ROUTED_EXPERTS_MXFP8 is set. Every other weight stays as the checkpoint has it.

The weight loader quantizes each BF16 expert tensor straight into the FP8 parameters, in aiter's shuffled layout, so
a checkpoint load and an online update take the same path, no BF16 copy of the experts is kept, and the parameters
never move (CUDA graphs hold their addresses). It also takes experts the trainer quantized before sending
(--rollout-routed-expert-format mxfp8): per-expert float8_e4m3fn weights plus uint8 weight_scale_inv exponents.
"""

from __future__ import annotations

import logging
import os

import torch

from sglang.srt.layers.quantization.fp8_utils import mxfp8_group_quantize
from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod
from sglang.srt.layers.utils.common import set_weight_attrs

logger = logging.getLogger(__name__)

ENV = "SGLANG_ROUTED_EXPERTS_MXFP8"
GROUP = 32
LANE = 16  # rows per lane group of aiter's (16, 16) weight shuffle
# Experts quantized at once: bounds the temporary memory of an online update.
EXPERTS_PER_CHUNK = 64
GATE_UP = {"w1": 0, "w3": 1}


def _shuffle_weight(q: torch.Tensor) -> torch.Tensor:
    """[E, N, K] -> [E, N/16, K*16], the per-shard form of aiter.ops.shuffle.shuffle_weight_a16w4."""
    e, n, k = q.shape
    return q.view(e, n // LANE, LANE, k // 64, 4, 16).permute(0, 1, 3, 4, 2, 5).reshape(e, n // LANE, -1)


class Mxfp8RoutedExpertsMethod(UnquantizedFusedMoEMethod):
    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        with_bias: bool = False,
        **extra_weight_attrs,
    ):
        inter, hidden = intermediate_size_per_partition, hidden_size
        if with_bias or not layer.moe_runner_config.is_gated or layer.moe_runner_config.activation != "silu":
            raise ValueError(f"{ENV} supports gated SiLU experts without bias only")
        if layer.moe_ep_size != 1 or inter % 128 or hidden % 256 or params_dtype != torch.bfloat16:
            raise ValueError(
                f"{ENV} needs BF16 weights, moe_ep_size 1, intermediate % 128 == 0 and hidden % 256 == 0, got "
                f"{params_dtype}, {layer.moe_ep_size}, {inter}, {hidden}"
            )
        if layer.num_fused_shared_experts and os.environ[ENV] != "with_shared":
            raise ValueError(f"{ENV}=1 keeps the shared expert in BF16: pass --disable-shared-experts-fusion")
        self.with_bias = False
        fp8, u8 = torch.float8_e4m3fn, torch.uint8
        k2 = (inter // GROUP + 7) // 8 * 8  # aiter pads each row's scales to a multiple of 8
        for name, data in (
            ("w13_weight", torch.empty(num_experts, 2 * inter, hidden, dtype=fp8)),
            ("w2_weight", torch.empty(num_experts, hidden, inter, dtype=fp8)),
            # 127 is 2**0, the value aiter expects in the padding
            ("w13_weight_scale_inv", torch.full((num_experts * 2 * inter, hidden // GROUP), 127, dtype=u8)),
            ("w2_weight_scale_inv", torch.full((num_experts * hidden, k2), 127, dtype=u8)),
        ):
            param = torch.nn.Parameter(data, requires_grad=False)
            layer.register_parameter(name, param)
            set_weight_attrs(param, extra_weight_attrs)

        def load_experts(loaded: torch.Tensor, shard_id: str, first_expert: int = 0):
            self._load_experts(layer, loaded, shard_id, first_expert)

        def load_one(param, loaded_weight, weight_name, shard_id, expert_id):
            self._load_experts(layer, loaded_weight[None], shard_id, expert_id)

        def load_one_scale(param, loaded_weight, weight_name, shard_id, expert_id):
            if loaded_weight.dtype != torch.uint8:
                raise ValueError(f"expected uint8 exponents for {weight_name}, got {loaded_weight.dtype}")
            self._put_scale(layer, self._rank_slice(layer, loaded_weight[None], shard_id, GROUP), shard_id, expert_id)

        for param in (layer.w13_weight, layer.w2_weight):
            param.weight_loader = load_one
            param.load_fused_experts = load_experts
        for param in (layer.w13_weight_scale_inv, layer.w2_weight_scale_inv):
            param.weight_loader = load_one_scale
        logger.info_once(
            f"Routed experts in MXFP8 (1x{GROUP}): {num_experts} experts, {layer.num_fused_shared_experts} of them shared"
        )

    def _rank_slice(self, layer, loaded: torch.Tensor, shard_id: str, cols_per_entry: int = 1) -> torch.Tensor:
        """This rank's part of [n, rows, cols / cols_per_entry]: rows of gate and up, columns of down."""
        hidden, inter = layer.hidden_size, layer.intermediate_size_per_partition
        full = inter * layer.moe_tp_size
        want = (full, hidden // cols_per_entry) if shard_id in GATE_UP else (hidden, full // cols_per_entry)
        if loaded.ndim != 3 or tuple(loaded.shape[1:]) != want:
            raise ValueError(f"unexpected expert tensor {tuple(loaded.shape)} {loaded.dtype} for {shard_id}")
        dim = 1 if shard_id in GATE_UP else 2
        size = loaded.shape[dim] // layer.moe_tp_size
        return loaded.narrow(dim, size * layer.moe_tp_rank, size).to(layer.w2_weight.device)

    def _load_experts(self, layer, loaded: torch.Tensor, shard_id: str, first_expert: int) -> None:
        """Load this rank's slice of [n, rows, cols] experts: FP8 data as it is (its scales come as their own
        tensors), anything wider quantized here. The slices cut between groups of 32, so quantizing before or after
        slicing gives the same bytes."""
        x = self._rank_slice(layer, loaded, shard_id)
        if x.dtype == torch.float8_e4m3fn:
            self._put_weight(layer, x, shard_id, first_expert)
            return
        if not x.is_floating_point() or x.element_size() < 2:
            raise ValueError(f"unexpected expert dtype {x.dtype} for {shard_id}")
        for start in range(0, x.shape[0], EXPERTS_PER_CHUNK):
            chunk = x[start : start + EXPERTS_PER_CHUNK].to(torch.bfloat16).contiguous()
            e, n, k = chunk.shape
            q, s = mxfp8_group_quantize(chunk.view(-1, k))
            self._put_weight(layer, q.view(e, n, k), shard_id, first_expert + start)
            self._put_scale(layer, s.view(e, n, k // GROUP), shard_id, first_expert + start)

    def _put_weight(self, layer, q: torch.Tensor, shard_id: str, a: int) -> None:
        e, n, _ = q.shape
        q = _shuffle_weight(q.contiguous())
        if shard_id in GATE_UP:
            layer.w13_weight.data[a : a + e].view(e, n // LANE, 2, -1)[:, :, GATE_UP[shard_id]].copy_(q)
        else:
            layer.w2_weight.data[a : a + e].view(e, n // LANE, -1).copy_(q)

    def _put_scale(self, layer, s: torch.Tensor, shard_id: str, a: int) -> None:
        e, n, groups = s.shape
        if shard_id in GATE_UP:
            ng, kg = n // LANE, groups // 8
            s = s.reshape(e, ng, LANE, kg, 2, 4).permute(0, 1, 3, 5, 2, 4)
            dst = layer.w13_weight_scale_inv.data[a * 2 * n : (a + e) * 2 * n]
            dst.view(e, ng, kg, 4, LANE, 2, 2)[..., GATE_UP[shard_id]].copy_(s)
        else:
            k2 = layer.w2_weight_scale_inv.shape[1]
            if k2 != groups:
                s = torch.nn.functional.pad(s, (0, k2 - groups), value=127)
            s = s.reshape(e * n // 32, 2, LANE, k2 // 8, 2, 4).permute(0, 3, 5, 2, 4, 1)
            layer.w2_weight_scale_inv.data[a * n : (a + e) * n].copy_(s.reshape(e * n, k2))

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        layer.w13_weight.is_shuffled = True
        layer.w2_weight.is_shuffled = True

    def create_moe_runner(self, layer, moe_runner_config):
        super().create_moe_runner(layer, moe_runner_config)
        if self._aiter_runner is None:
            raise ValueError(f"{ENV} needs aiter (SGLANG_USE_AITER=1, --moe-runner-backend auto or aiter)")

    def apply(self, layer, dispatch_output):
        from aiter.ops.flydsl.moe_common import GateMode

        from sglang.srt.layers.moe.moe_runner.aiter import AiterMoeQuantInfo, AiterQuantType

        quant_info = AiterMoeQuantInfo(
            w13_weight=layer.w13_weight,
            w2_weight=layer.w2_weight,
            quant_type=AiterQuantType.PER_1X32,
            w13_scale=layer.w13_weight_scale_inv,
            w2_scale=layer.w2_weight_scale_inv,
            expert_mask=layer.dispatcher.expert_mask_gpu,
            fused_moe_kwargs={"gate_mode": GateMode.INTERLEAVE.value},
        )
        return self._aiter_runner.run(dispatch_output, quant_info)
