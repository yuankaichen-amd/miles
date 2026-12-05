import ast
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "flydsl_rl"))

import build_flydsl_tasks as B  # noqa: E402
import decontam  # noqa: E402
import gemm_tasks as G  # noqa: E402

REFERENCE = '''import torch
import torch.nn as nn


def module_fn(x: torch.Tensor, weight: torch.Tensor, scale: float = 0.5) -> torch.Tensor:
    return torch.relu(x @ weight.t()) * scale


class Model(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n, n))

    def forward(self, x, fn=module_fn):
        return fn(x, self.weight)


batch_size = 16
n = 32


def get_inputs():
    return [torch.randn(batch_size, n)]


def get_init_inputs():
    return [n]
'''


def test_stub_is_importable_and_unimplemented():
    code = B.stub(REFERENCE)
    namespace = {}
    exec(compile(code, "kernel.py", "exec"), namespace)
    assert "flydsl_module_fn" in namespace
    fn = next(n for n in ast.parse(code).body if isinstance(n, ast.FunctionDef))
    assert ast.unparse(fn.args) == "x, weight, scale=0.5"
    assert isinstance(fn.body[0], ast.Raise)


def test_reference_without_fn_hook_is_rejected():
    assert B.module_fn_args(REFERENCE.replace("def forward(self, x, fn=module_fn):", "def forward(self, x):")) is None


def test_seed_rename_and_task_name():
    assert B.seed_kernel("def module_fn(x):\n    return module_fn_impl(x)\n_c = module_fn\n") == \
        "def flydsl_module_fn(x):\n    return module_fn_impl(x)\n_c = flydsl_module_fn\n"
    assert B.task_name({"task_id": "A3::gpumode::101"}, "conv") == "torch2flydsl/t_a3_conv_gpumode101"
    assert B.task_name({"task_id": "A::a24b5073-40cd-4176-9ef5-921a2fa4a46c"}, "gemm") == \
        "torch2flydsl/t_a_gemm_a24b507340cd4176"


def test_package_cases_agree_between_harness_manifest_and_actions():
    scan = {"perturb_ok": True, "perturb_consts": ["batch_size"]}
    files = B.package_files({"pipeline": "A"}, REFERENCE, B.stub(REFERENCE), "# t\n\nbody\n", B.shapes(scan))
    harness = ast.parse(files["test_kernel_harness.py"])
    shapes = next(ast.literal_eval(n.value) for n in harness.body if isinstance(n, ast.Assign)
                  and getattr(n.targets[0], "id", "") == "SHAPES")
    actions = {}
    exec(files["scripts/task_actions.py"], actions)
    assert actions["EXPECTED_CASES"] == shapes
    assert shapes[2] == {"name": "perturbed_s1", "seed": 1, "overrides": {"batch_size": 7}, "perf": False}
    manifest = json.loads(files["cases.json"])["cases"]
    assert [c["checks"] for c in manifest] == [["correctness", "performance"], ["correctness"], ["correctness"]]
    assert actions["PERFORMANCE_IDS"] == {"test_case_0": "case_0000"}
    config = yaml.safe_load(files["config.yaml"])
    assert config["baseline"]["kind"] == "provided" and config["candidate"]["initial_state"] == "unimplemented"
    assert config["candidate"]["entrypoints"][0]["symbol"] == "flydsl_module_fn"


def test_b_packages_time_against_the_seed():
    config = yaml.safe_load(B.config({"pipeline": "B"}))
    assert config["baseline"] == {"kind": "initial_candidate", "correctness_policy": "required", "language": "flydsl"}
    assert config["candidate"]["initial_state"] == "implemented"
    assert config["candidate"]["initial_language"] == "flydsl"


def test_no_perturbed_case_when_reference_breaks():
    assert [s["name"] for s in B.shapes({"perturb_ok": False, "perturb_consts": ["height"]})] == \
        ["default_s42", "default_s43"]


def _row(ops, mats, family="conv"):
    return {"family": family, "meta_ok": True, "ops": dict.fromkeys(ops, 1), "mat_calls": mats}


def test_decontam_families():
    assert decontam.reason(_row([], {"convolution": 1}), "x = F.conv2d(x, w, b)") == "standalone_conv"
    assert decontam.reason(_row(["add"], {"convolution": 1}), "") == "standalone_conv"
    assert decontam.reason(_row(["relu"], {"convolution": 1}), "") is None
    assert decontam.reason(_row([], {"mm": 1}, "gemm"), "") is None
    assert decontam.reason(_row([], {"bmm": 1}, "gemm"), "") is None
    assert decontam.reason(_row(["_softmax"], {}, "softmax"), "") == "standalone_softmax"
    assert decontam.reason(_row(["_softmax", "mul"], {"bmm": 2}, "other"), "") == "attention"
    assert decontam.reason(_row(["native_layer_norm"], {}, "norm"), "") == "standalone_norm"
    assert decontam.reason(_row(["native_layer_norm", "gelu"], {"addmm": 1}, "norm"), "") is None
    assert decontam.reason(_row(["mul", "cos"], {}, "other"), "def apply_rotary(x): pass") == "rope"
    assert decontam.reason(_row(["sigmoid"], {"mm": 1}, "other"),
                           "# channel attention\ny = x * torch.sigmoid(s)") is None
    assert decontam.reason(_row([], {}, "attention"), "") == "family_tag:attention"


def test_gemm_roofline_and_distance():
    spec = next(s for s in G.specs() if s["key"] == "bf16")
    assert G.roofline(spec, (4096, 4096, 4096))["bound"] == "MFMA"
    assert G.roofline(spec, (16, 4096, 4096))["bound"] == "memory"
    assert G.log_distance((128, 8192, 8192), (128, 8192, 8192)) == 0
    assert abs(G.log_distance((1024, 1, 1), (2048, 1, 1)) - 1.0) < 1e-9
    source = G.model_source(spec, (64, 128, 256))
    assert "\nM = 64\nN = 128\nK = 256\n" in source and "def forward(self, a, w, fn=module_fn)" in source


def test_sweep_s_task_and_val_split():
    import sweep_analyze as S  # noqa: PLC0415

    assert S.s_task_of(None, None) == (2.0, False)
    assert S.s_task_of(3.0, None) == (6.0, False)
    assert S.s_task_of(3.0, 4.0) == (4.0, True)
    assert S.s_task_of(5.0, 4.0) == (6.25, True)  # never below 1.25 x the measured best
    keys = [("A", "memory")] * 300 + [("A3", "MFMA")] * 100 + [("B", "memory")] * 4
    picked = S.stratified_val(keys, 0.05, 0)
    assert len(picked) == 20 and not any(keys[i][0] == "B" for i in picked)
    assert sum(keys[i] == ("A3", "MFMA") for i in picked) == 5
