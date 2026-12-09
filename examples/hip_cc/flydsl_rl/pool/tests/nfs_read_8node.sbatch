#!/bin/bash
#SBATCH --job-name=pool-nfs-read8
#SBATCH --partition=amd-arad-burst
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=none
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --exclude=useocpm2m-097-033,useocpm2m-097-039
#SBATCH --output=/shared_inference/yuankach/glm53/logs/pool-tests/%x-%j.out
# Aggregate NFS read of one checkpoint, laid out as the trainer loads it: node n reads
# rank files 8n..8n+7 with one stream per rank, all 8 nodes at once. Then a warm re-read.
# Host-side dd only; no container, no GPUs.
CK=${CK:-/shared_inference/yuankach/glm53/ckpt/glm53-flydsl-rl-base}
D=${CK}/iter_$(printf %07d "$(cat "${CK}/latest_checkpointed_iteration.txt")")
echo "nodes ${SLURM_JOB_NODELIST} dir ${D}"
run() {
  local label=$1
  local t0 t1; t0=$(date +%s.%N)
  srun --ntasks-per-node=1 bash -c '
    n=${SLURM_NODEID}; s=$(date +%s.%N); g=0
    for r in $(seq $((8*n)) $((8*n+7))); do f='"${D}"'/__${r}_0.distcp; g=$((g+$(stat -c %s $f))); dd if=$f of=/dev/null bs=16M status=none & done; wait
    e=$(date +%s.%N)
    awk -v h=$(hostname) -v l='"${label}"' -v g=$g -v a=$s -v b=$e "BEGIN{printf \"NODE %s %s %.1f GB %.1f s %.2f GB/s\n\", h, l, g/1e9, b-a, g/1e9/(b-a)}"'
  t1=$(date +%s.%N)
  awk -v l="${label}" -v a="$t0" -v b="$t1" 'BEGIN{printf "AGG %s wall %.1f s\n", l, b-a}'
}
run cold
run warm
