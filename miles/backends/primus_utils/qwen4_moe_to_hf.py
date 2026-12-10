"""Megatron -> HF weight-update conversion for Primus' Qwen4-MoE (`model_type: qwen4_moe`).

The inverse of Primus' `qwen4_moe_hf_loader`. Names are the HF release names
(`model.language_model.layers.N...`, `lm_head.weight`); routed experts are emitted one per
expert (`mlp.experts.{e}.{gate_proj,up_proj,down_proj}.weight`, global `e`), which SGLang's
loader accepts next to the fused checkpoint layout. The n-gram table is not a parameter and
is never sent.

TP-gathered inputs arrive as the concatenation of every rank's local tensor. Three Primus
parameters fuse several HF projections per rank, so they are split per rank first:

    linear_attn.in_proj   [q_r | k_r | v_r | z_r | b_r | a_r] per rank
    linear_attn.conv1d    [q_r | k_r | v_r] per rank
    self_attn.linear_qkv  [q_proj_r | k_proj_r | v_proj_r] per rank
"""

import functools
import re

import torch

from miles.utils.hf_utils.config import load_hf_config

PREFIX = "model.language_model."

_LAYER_PATTERN = re.compile(r"module\.module\.decoder\.layers\.(\d+)\.(.+)")
_EXPERT_PATTERN = re.compile(r"mlp\.experts\.linear_fc([12])\.weight(\d+)")

_HC = {
    "hc_norm_weight": "hc_norm.weight",
    "input_mix_weight_down": "input_mix_weight_down.weight",
    "input_mix_weight_up": "input_mix_weight_up.weight",
    "block_inject_weight": "block_inject_weight.weight",
}
_DIRECT = {
    "ple.key_proj.weight": "ple.key_proj.weight",
    "ple.value_proj.weight": "ple.value_proj.weight",
    "ple.norm_key_weight": "ple.norm_key.weight",
    "ple.norm_query_weight": "ple.norm_query.weight",
    "ple.norm_conv_weight": "ple.norm_conv.weight",
    "ple.conv1d_weight": "ple.conv1d.weight",
    "self_attn.q_layernorm_weight": "self_attn.q_norm.weight",
    "self_attn.k_layernorm_weight": "self_attn.k_norm.weight",
    "self_attn.o_proj.weight": "self_attn.o_proj.weight",
    "self_attn.indexer.index_qk_proj.weight": "self_attn.indexer.index_qk_proj.weight",
    "self_attn.indexer.q_layernorm_weight": "self_attn.indexer.q_layernorm.weight",
    "self_attn.indexer.k_layernorm_weight": "self_attn.indexer.k_layernorm.weight",
    "linear_attn.A_log": "linear_attn.A_log",
    "linear_attn.dt_bias": "linear_attn.dt_bias",
    "linear_attn.norm.weight": "linear_attn.norm.weight",
    "linear_attn.out_proj.weight": "linear_attn.out_proj.weight",
    "mlp.router.weight": "mlp.gate.weight",
    "mlp.shared_experts.linear_fc2.weight": "mlp.shared_expert.down_proj.weight",
    "mlp.shared_experts.gate_weight": "mlp.shared_expert_gate.weight",
}
_TOP_LEVEL = {
    "module.module.embedding.word_embeddings.weight": PREFIX + "embed_tokens.weight",
    "module.module.output_layer.weight": "lm_head.weight",
}


@functools.cache
def _text_config(hf_checkpoint: str):
    cfg = load_hf_config(hf_checkpoint)
    return getattr(cfg, "text_config", cfg)  # config-access-exempt: composite (VLM) configs nest the text model


def _split_per_rank(param: torch.Tensor, sizes: list[int], tp: int) -> list[torch.Tensor]:
    """Rank-concatenated ``[part_0 / tp | part_1 / tp | ...] * tp`` -> full ``[part_0, part_1, ...]``."""
    local = [s // tp for s in sizes]
    ranks = param.chunk(tp, dim=0)
    per_rank = [torch.split(r, local, dim=0) for r in ranks]
    return [torch.cat([per_rank[r][i] for r in range(tp)], dim=0) for i in range(len(sizes))]


def _layer_to_hf(args, layer_idx: str, rest: str, param: torch.Tensor) -> list[tuple[str, torch.Tensor]]:
    prefix = f"{PREFIX}layers.{layer_idx}."
    tp = getattr(args, "backend", args).tensor_model_parallel_size  # config-access-exempt: trainer configs nest the Megatron namespace

    expert = _EXPERT_PATTERN.fullmatch(rest)
    if expert is not None:
        fc, e = expert.groups()
        ex = f"{prefix}mlp.experts.{e}."
        if fc == "1":
            gate, up = param.chunk(2, dim=0)
            return [(ex + "gate_proj.weight", gate), (ex + "up_proj.weight", up)]
        return [(ex + "down_proj.weight", param)]

    head, _, tail = rest.partition(".")
    if head in ("attn_hyper_connection", "mlp_hyper_connection"):
        return [(f"{prefix}{head}.{_HC[tail]}", param)]
    if rest in _DIRECT:
        return [(prefix + _DIRECT[rest], param)]

    cfg = _text_config(args.hf_checkpoint)
    if rest == "mlp.shared_experts.linear_fc1.weight":
        gate, up = param.chunk(2, dim=0)
        return [(prefix + "mlp.shared_expert.gate_proj.weight", gate), (prefix + "mlp.shared_expert.up_proj.weight", up)]
    if rest in ("linear_attn.in_proj.weight", "linear_attn.conv1d.weight"):
        kd = cfg.linear_num_key_heads * cfg.linear_key_head_dim
        vd = cfg.linear_num_value_heads * cfg.linear_value_head_dim
        attn = prefix + "linear_attn."
        if rest == "linear_attn.conv1d.weight":
            q, k, v = _split_per_rank(param, [kd, kd, vd], tp)
            return [(attn + "conv1d.weight", torch.cat([q, k, v], dim=0))]
        nv = cfg.linear_num_value_heads
        q, k, v, z, b, a = _split_per_rank(param, [kd, kd, vd, vd, nv, nv], tp)
        return [
            (attn + "in_proj_qkv.weight", torch.cat([q, k, v], dim=0)),
            (attn + "in_proj_z.weight", z),
            (attn + "in_proj_b.weight", b),
            (attn + "in_proj_a.weight", a),
        ]
    if rest == "self_attn.linear_qkv.weight":
        d = cfg.head_dim
        q, k, v = _split_per_rank(
            param, [2 * cfg.num_attention_heads * d, cfg.num_key_value_heads * d, cfg.num_key_value_heads * d], tp
        )
        attn = prefix + "self_attn."
        return [(attn + "q_proj.weight", q), (attn + "k_proj.weight", k), (attn + "v_proj.weight", v)]

    raise ValueError(f"Unknown Primus Qwen4-MoE parameter: layer {layer_idx}, {rest}")


def convert_primus_qwen4_moe_to_hf(args, name, param):
    if name in _TOP_LEVEL:
        return [(_TOP_LEVEL[name], param)]
    m = re.fullmatch(r"module\.module\.decoder\.hyper_connection_mixer\.(\w+)", name)
    if m is not None:
        return [(f"{PREFIX}hyper_connection_mixer.{_HC[m.group(1)]}", param)]
    match = _LAYER_PATTERN.fullmatch(name)
    if match is None:
        raise ValueError(f"Unknown Primus Qwen4-MoE parameter: {name}")
    return _layer_to_hf(args, *match.groups(), param)
