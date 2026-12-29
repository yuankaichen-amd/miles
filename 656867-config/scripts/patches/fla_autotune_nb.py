"""Let fla's GDN causal_conv1d and gated-norm kernels skip re-autotuning per microbatch size.

Their autotune keys include NB (= cdiv(B*T, 1024) for causal_conv1d, cdiv(T, 65536) for layer_norm_gated), a
tl.constexpr that changes with the microbatch token count. With dynamic batching every new NB triggers a full
autotune (16 configs compiled + benchmarked) in every trainer process while the other pipeline stages wait, which
made Qwen3.5-397B train steps take ~390 s instead of ~40 s. With FLA_AUTOTUNE_IGNORE_NB=1 at runtime, NB is left out
of the key: each kernel autotunes once per (D, W, dtypes) and a new NB only compiles the chosen config.
Idempotent; without the env var the kernels behave as upstream.
"""
import pathlib
import re

import fla.modules.conv.triton.kernels as conv
import fla.modules.fused_norm_gate as norm

HEADER = "import os as _os\n_FLA_NB_KEY = [] if _os.environ.get('FLA_AUTOTUNE_IGNORE_NB') == '1' else ['NB']\n"

for mod, expected in ((conv, 2), (norm, 2)):
    p = pathlib.Path(mod.__file__)
    s = p.read_text()
    if "_FLA_NB_KEY" in s:
        print("fla autotune NB patch: already applied to", p)
        continue
    new, n = re.subn(r"key=\[([^\]]*?)['\"]NB['\"],?\s*([^\]]*)\]", r"key=[\1\2] + _FLA_NB_KEY", s)
    assert n == expected, f"{p}: expected {expected} autotune keys with NB, found {n}; re-check the patch"
    new = new.replace("import triton\n", HEADER + "import triton\n", 1)
    assert HEADER in new, f"{p}: no 'import triton' line to anchor the header"
    p.write_text(new)
    print("fla autotune NB patch: applied to", p)
