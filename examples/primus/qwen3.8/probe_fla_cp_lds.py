"""Which configs of fla's CP merge kernel (fla/ops/cp/chunk_delta_h.py merge_fwd_bwd_kernel) fit in this GPU's LDS,
at Qwen3.8-27B's GDN shape (K=V=128; HV 48 at TP1, 24 at TP2; LDS use does not depend on HV). Runs each config
directly, bypassing the autotuner. The stock autotuner tries num_stages 2-4 only: if none of those print ok, run
patch_fla_cp_autotune.sh with FLA_CP_STAGE1=1.

usage: python probe_fla_cp_lds.py [--hv 48]
"""

import argparse
import itertools

import torch
import triton

from fla.ops.cp import chunk_delta_h as m

p = argparse.ArgumentParser()
p.add_argument("--hv", type=int, default=48)
HV = p.parse_args().hv
K = V = 128
props = triton.runtime.driver.active.utils.get_device_properties(torch.cuda.current_device())
print(f"arch {torch.cuda.get_device_properties(0).gcnArchName} LDS {props['max_shared_mem'] // 1024} KB")
jit = m.merge_fwd_bwd_kernel.fn.fn
fits_stock = False
for svf in (False, True):
    h = torch.zeros(HV, V, K, device="cuda") if svf else torch.zeros(HV, K, V, device="cuda")
    ag = torch.randn(2, HV, K, K + V, device="cuda") * 0.01
    for nw, ns, BV in itertools.product([1, 2, 4], [1, 2, 3, 4], [16, 32, 64]):
        try:
            k = jit[(triton.cdiv(V, BV), HV)](
                h, ag, 1, 1, None, None, None, None, HV=HV, K=K, V=V, BV=BV, BK=K, FORWARD=True,
                INTRACARD_MODE=False, NUM_SEQ_ENTRIES=0, HAS_H0=False, STATE_V_FIRST=svf, num_warps=nw, num_stages=ns)
            torch.cuda.synchronize()
            res = f"ok shared={k.metadata.shared}"
            fits_stock |= ns >= 2
        except Exception as e:
            res = f"FAIL {type(e).__name__}: {str(e)[:80]}"
        print(f"state_v_first={svf} num_warps={nw} num_stages={ns} BV={BV}: {res}", flush=True)
print(f"stock autotune (num_stages 2-4) has a fitting config: {fits_stock}")
