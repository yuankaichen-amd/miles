"""Let fla's context-parallel GDN merge kernel fit MI300's 64 KB LDS.

merge_fwd_bwd_kernel only autotunes BV in {32, 64} with 2-4 pipeline stages; on gfx942 every one of
those needs more than 64 KB of shared memory, so the autotuner falls back to a config that cannot launch
(OutOfResources: Required 81920, Hardware limit 65536). Adds BV=16 and num_stages=1. Idempotent.
"""
import pathlib

import fla.ops.cp.chunk_delta_h as m

p = pathlib.Path(m.__file__)
s = p.read_text()
old = """        triton.Config({'BV': BV}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in [2, 4]
        for num_stages in [2, 3, 4]
        for BV in [32, 64]"""
new = """        triton.Config({'BV': BV}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in [2, 4]
        for num_stages in [1, 2, 3, 4]
        for BV in [16, 32, 64]"""
if new in s:
    print("fla cp LDS patch: already applied")
else:
    assert old in s, "fla merge_fwd_bwd_kernel autotune block changed; re-check the patch"
    p.write_text(s.replace(old, new, 1))
    print("fla cp LDS patch: applied to", p)
