"""Blind decontamination of train_v3 against the aka13 and AKA v3 operator families (plan B.2).

A row is dropped when its target operator belongs to an eval family at any shape or dtype. Composite blocks
(Conv+ReLU, Linear+GELU, an MLP) stay. Standalone and batched GEMM stay: Yuankai allowed them explicitly. The rule
uses the aten ops the reference dispatches (from ``pool_scan``) plus identifiers in its source.
"""

from __future__ import annotations

import re

CHEAP = {"add", "sub", "rsub", "mul", "div", "neg", "to", "_to_copy", "where", "masked_fill"}
NORM = {"pow", "mean", "rsqrt", "sqrt", "var", "var_mean", "native_layer_norm", "sum", "linalg_vector_norm", "norm",
        "_fused_rms_norm", "rms_norm", "reciprocal", "std", "std_mean"}
SOFTMAX = {"_softmax", "_log_softmax", "_safe_softmax", "exp", "amax", "max", "sum", "log", "logsumexp"}
ACT = {"silu", "gelu", "sigmoid", "tanh", "erf", "glu", "relu", "exp", "pow", "softplus"}
QUANT = {"round", "clamp", "amax", "abs", "max", "floor", "ceil", "clamp_min", "clamp_max", "sign"}

ROPE_TEXT = re.compile(r"rotary|\brope\b|apply_rope|rotate_half|freqs_cis|\bsinusoid", re.I)
ATTN_TEXT = re.compile(r"\battention\b|\battn\b|multihead|scaled_dot_product|kv_?cache|paged", re.I)
MOE_TEXT = re.compile(r"\bmoe\b|mixture.of.experts|num_experts|n_experts|\bexperts?\b|\brouter\b|expert_", re.I)
SSM_TEXT = re.compile(r"mamba|selective.?scan|\bssm\b|state.?space|delta.?rule|gated.?delta|\bgdn\b|causal_conv1d|"
                      r"\bkda\b|linear.?attention", re.I)
JAGGED_TEXT = re.compile(r"jagged", re.I)
GATED_TEXT = re.compile(r"swiglu|geglu|reglu|silu_and_mul|gelu_and_mul|\bglu\b|gate_up|act_and_mul", re.I)
QUANT_TEXT = re.compile(r"quant|\bfp8\b|float8|mxfp|e4m3|e5m2|\bint8\b|\bfp4\b", re.I)
NORM_TEXT = re.compile(r"rms|layer_?norm|LayerNorm", re.I)

GEMM_OPS = {"mm", "addmm", "bmm", "baddbmm", "_scaled_mm", "_int_mm", "addbmm", "matmul"}
CONV_OPS = {"convolution", "_convolution", "conv1d", "conv2d", "conv3d", "conv_transpose1d", "conv_transpose2d",
            "conv_transpose3d", "cudnn_convolution", "miopen_convolution"}


def mat_kinds(mat_calls: dict[str, int]) -> dict[str, int]:
    kinds: dict[str, int] = {}
    for name, n in mat_calls.items():
        base = name.replace("aten.", "").split(".")[0]
        kind = ("sdpa" if "scaled_dot_product" in base or "flash_attention" in base or "efficient_attention" in base
                else "gemm" if base in GEMM_OPS else "conv" if base in CONV_OPS else "other_mat")
        kinds[kind] = kinds.get(kind, 0) + n
    return kinds


def reason(row: dict, source: str) -> str | None:
    """Drop reason, or None to keep. ``row`` is a pool_scan record of the default-shape run."""
    tag = row.get("family", "")
    if tag in ("attention", "rope", "moe"):
        return f"family_tag:{tag}"
    code = _strip_comments(source)
    ops = set(row.get("ops") or {})
    kinds = mat_kinds(row.get("mat_calls") or {})
    softmax = bool(ops & {"_softmax", "_log_softmax", "_safe_softmax"})
    if kinds.get("sdpa") or (softmax and kinds.get("gemm", 0) >= 2) or (ATTN_TEXT.search(code) and
                                                                       (softmax or kinds.get("gemm", 0) >= 2)):
        return "attention"
    if ROPE_TEXT.search(code):
        return "rope"
    if MOE_TEXT.search(code):
        return "moe"
    if SSM_TEXT.search(code):
        return "state_space"
    if JAGGED_TEXT.search(code):
        return "jagged_bmm"
    if not row.get("meta_ok"):
        return None
    heavy = ops - CHEAP
    if set(kinds) == {"conv"} and not heavy:
        return "standalone_conv"
    if kinds:
        return None
    if heavy and heavy <= NORM and ("native_layer_norm" in heavy or "_fused_rms_norm" in heavy or "rms_norm" in heavy
                                    or (NORM_TEXT.search(code) and heavy & {"rsqrt", "sqrt", "var", "var_mean",
                                                                            "linalg_vector_norm", "norm"})):
        return "standalone_norm"
    if heavy and heavy <= SOFTMAX and (softmax or {"exp", "sum"} <= heavy):
        return "standalone_softmax"
    if heavy and heavy <= ACT and GATED_TEXT.search(code):
        return "standalone_gated_activation"
    if heavy and heavy <= QUANT | CHEAP | {"to"} and QUANT_TEXT.search(code):
        return "standalone_quant"
    return None


def _strip_comments(source: str) -> str:
    """Identifiers and calls only: docstrings and comments name ops loosely ("channel attention")."""
    source = re.sub(r'"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'', "", source)
    return re.sub(r"#[^\n]*", "", source)
