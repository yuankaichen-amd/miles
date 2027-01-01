"""Add SGLANG_ROUTED_EXPERTS_MXFP8 to the image's SGLang: routed MoE experts quantized to MXFP8 from BF16 weights, on
load and on every online update. Off unless the variable is set. Idempotent; exits non-zero if the code to edit moved.

Also installs the MoE kernel choices for these experts at TP8, from aiter's gemm_moe_tune.py on one MI355 node: aiter
merges every table in model_configs/. Only MXFP8 rows, so a BF16 engine picks the same kernels as without it."""

import pathlib
import shutil
import sys

from check_kernel_table import check

AITER_TABLES = pathlib.Path("/sgl-workspace/aiter/aiter/configs/model_configs")
SRT = pathlib.Path("/sgl-workspace/sglang/python/sglang/srt")
HERE = pathlib.Path(__file__).resolve().parent
MARK = "SGLANG_ROUTED_EXPERTS_MXFP8"

EDITS = {
    # Method choice for layers that have no quantization config.
    SRT / "layers/moe/fused_moe_triton/layer.py": (
        """            if self.quant_method is None:
                self.quant_method = UnquantizedFusedMoEMethod(
""",
        f"""            if self.quant_method is None and os.environ.get("{MARK}", "0") != "0":
                from sglang.srt.layers.quantization.mxfp8_routed_experts import (
                    Mxfp8RoutedExpertsMethod,
                )

                self.quant_method = Mxfp8RoutedExpertsMethod()
            if self.quant_method is None:
                self.quant_method = UnquantizedFusedMoEMethod(
""",
    ),
    # The checkpoint and the trainer send all experts of a layer in one tensor: quantize it as one. Both Qwen3.5
    # loaders (text-only and multimodal) have this code.
    SRT / "models/qwen3_5.py": (
        """            param = params_dict[name]
            weight_loader = param.weight_loader
            # let ep moe layer""",
        f"""            param = params_dict[name]
            load_fused_experts = getattr(param, "load_fused_experts", None)
            if load_fused_experts is not None:  # {MARK}
                load_fused_experts(loaded_weight, shard_id)
                return True
            weight_loader = param.weight_loader
            # let ep moe layer""",
    ),
}

check(HERE / "qwen3_5_397b_mxfp8_tuned_fmoe.csv")
shutil.copy(HERE / "qwen3_5_397b_mxfp8_tuned_fmoe.csv", AITER_TABLES)
shutil.copy(HERE / "mxfp8_routed_experts.py", SRT / "layers/quantization/mxfp8_routed_experts.py")
for path, (old, new) in EDITS.items():
    text = path.read_text()
    if MARK in text:
        continue
    if old not in text:
        sys.exit(f"sglang mxfp8 experts patch: the code to edit is not in {path}")
    text = text.replace(old, new)
    if "os.environ" in new and "\nimport os\n" not in text:
        text = text.replace("\nimport logging\n", "\nimport logging\nimport os\n", 1)
        assert "\nimport os\n" in text, path
    path.write_text(text)
    print(f"sglang mxfp8 experts patch: applied to {path}")
