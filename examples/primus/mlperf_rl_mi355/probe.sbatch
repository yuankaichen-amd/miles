#!/bin/bash
#SBATCH --job-name=mlperf-rl-probe
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --time=01:30:00
#SBATCH --output=/shared_nfs/yuankach/mlperf-rl/logs/probe-%j.out
# One-node environment probe: image contents, RoCE GIDs on the Pollara NICs, NFS read bandwidth.
set -uo pipefail
source /shared_nfs/yuankach/mlperf-rl/scripts/env.sh
echo "=== $(date -u) $(hostname)"
echo "=== gids"
for d in ${IB_HCA//,/ }; do
  for g in 0 1 2 3; do
    gid=$(cat /sys/class/infiniband/$d/ports/1/gids/$g 2>/dev/null); t=$(cat /sys/class/infiniband/$d/ports/1/gid_attrs/types/$g 2>/dev/null)
    [ -n "$gid" ] && echo "$d gid$g $gid $t"
  done
done | grep -v "0000:0000:0000:0000:0000:0000:0000:0000"
ls /usr/lib/x86_64-linux-gnu/ | grep -i -E "ionic|anp|rccl-net" | head
echo "=== image"
docker image inspect ${IMAGE} >/dev/null 2>&1 || docker pull -q ${IMAGE}
docker run --rm --device=/dev/kfd --device=/dev/dri --group-add video ${IMAGE} bash -c '
  cat /opt/rocm/.info/version; python3 --version
  pip list 2>/dev/null | grep -i -E "^(torch|sglang|miles|megatron|transformer.engine|primus|flash.linear|fla|aiter|triton|ray|flydsl|mori|deep.?ep|vllm|nats)" 
  for d in /root/miles /sgl-workspace/miles /workspace/miles /root/Megatron-LM /sgl-workspace/sglang /root/Primus /root/Primus-Turbo; do
    [ -d $d/.git ] && echo "$d $(git -C $d log -1 --format="%h %ci %s" 2>/dev/null)"; done
  python3 -c "import primus_turbo,os;print(\"primus_turbo\",primus_turbo.__file__)" 2>&1 | tail -1
  python3 -c "import fla;print(\"fla\",fla.__version__)" 2>&1 | tail -1
  python3 -c "import miles,os;print(\"miles\",miles.__file__)" 2>&1 | tail -1
  ls /opt/rocm/lib | grep -i -E "anp|net-plugin|librccl-net" | head
  rocminfo 2>/dev/null | grep -m1 gfx'
echo "=== nfs read (O_DIRECT, 4 GB per stream from the FP8 397B shards)"
F=( $(ls -S /mnt/hf_cache/models--Qwen--Qwen3.5-397B-A17B-FP8/blobs/* | head -16) )
for n in 1 8 16; do
  t0=$(date +%s.%N)
  for i in $(seq 0 $((n-1))); do dd if=${F[$i]} of=/dev/null bs=16M count=256 iflag=direct status=none & done; wait
  t1=$(date +%s.%N); echo "streams=$n MB/s=$(python3 -c "print(round($n*4096/($t1-$t0)))")"
done
echo "=== nvme"; df -h /mnt/m2m_nobackup
echo "=== done $(date -u)"
