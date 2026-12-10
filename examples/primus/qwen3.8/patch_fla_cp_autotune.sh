#!/bin/bash
# In the training container, before the first context-parallel GDN forward. Idempotent, any ROCm arch.
#
# fla's CP GDN kernels (fla/ops/cp/chunk_delta_h.py) autotune only over num_stages 2/3/4, which need about
# 69-229 KB of LDS at Qwen3.8's GDN shape (K=V=128). With less LDS than the smallest of those, the autotuner has no
# valid config and raises OutOfResources at the first CP forward. num_stages=1 needs 16-64 KB.
#   gfx942 (MI300X, 64 KB LDS): needs the patch.
#   gfx950 (MI355X, 160 KB LDS): the smaller num_stages 2-4 configs should fit, so auto leaves fla alone;
#   probe_fla_cp_lds.py lists which configs fit on the local GPU.
# FLA_CP_STAGE1=auto (default) adds num_stages=1 to the candidates only when the GPU's LDS is below
# FLA_CP_MIN_LDS_KB (70); =1 always adds it (numerically identical, the autotuner still picks the fastest config);
# =0 leaves fla untouched.
set -euo pipefail
MODE=${FLA_CP_STAGE1:-auto}
read -r ARCH LDS < <(python3 -c "
import torch, triton
p = triton.runtime.driver.active.utils.get_device_properties(torch.cuda.current_device())
print(torch.cuda.get_device_properties(0).gcnArchName.split(':')[0], p['max_shared_mem'])")
echo "fla CP autotune: arch ${ARCH}, LDS $(( LDS / 1024 )) KB, FLA_CP_STAGE1=${MODE}"
if [ "${MODE}" = 0 ] || { [ "${MODE}" = auto ] && [ "${LDS}" -ge $(( ${FLA_CP_MIN_LDS_KB:-70} * 1024 )) ]; }; then
  echo "fla CP autotune: unpatched"
  exit 0
fi
F=$(python3 -c "import fla.ops.cp.chunk_delta_h as m; print(m.__file__)")
if grep -q "for num_stages in \[1, 2, 3, 4\]" "${F}"; then echo "fla CP autotune: already patched ${F}"; exit 0; fi
cp -n "${F}" "${F}.orig"
sed -i 's/for num_stages in \[2, 3, 4\]/for num_stages in [1, 2, 3, 4]/' "${F}"
grep -q "for num_stages in \[1, 2, 3, 4\]" "${F}" || { echo "fla CP autotune: pattern not found in ${F}"; exit 1; }
find "$(dirname "${F}")" -name "chunk_delta_h*.pyc" -delete
echo "fla CP autotune: patched ${F}"
