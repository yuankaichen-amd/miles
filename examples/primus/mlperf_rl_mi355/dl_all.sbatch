#!/bin/bash
#SBATCH --job-name=mlperf-rl-dl
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --time=24:00:00
#SBATCH --open-mode=append
#SBATCH --output=/shared_nfs/yuankach/mlperf-rl/logs/dl-%j.out
# Downloads the MLPerf llm_post_training inputs from MLCommons storage with its R2 downloader (resumable, MD5
# checked): the 700/251-row R2E-Gym-easy JSONLs, the Qwen3.5-397B-A17B BF16 checkpoint (mirrors HF revision
# 8472618112ab), and the R2E-Gym SIFs the JSONLs reference (951 of 2026). Safe to rerun; finished parts are skipped.
set -uo pipefail
source /shared_nfs/yuankach/mlperf-rl/scripts/env.sh
guard_resubmit ${ROOT}/scripts/dl_all.sbatch
echo "=== start $(date -u) on $(hostname)"
mkdir -p ${ROOT}/tools
[ -s ${ROOT}/tools/mlc-r2-downloader.sh ] || curl -s -o ${ROOT}/tools/mlc-r2-downloader.sh \
  https://raw.githubusercontent.com/mlcommons/r2-downloader/refs/heads/main/mlc-r2-downloader.sh
DL="bash ${ROOT}/tools/mlc-r2-downloader.sh"
B=https://training.mlcommons-storage.org
mkdir -p ${DATA_DIR} ${HF_397B} ${ROOT}/sifs/images
cd ${DATA_DIR} && $DL -d ${DATA_DIR} $B/metadata/benchmark-r2e-gym-easy.uri
(cd ${DATA_DIR} && sha256sum benchmark_r2e_gym_easy_train.jsonl benchmark_r2e_gym_easy_val.jsonl)
echo "expect e772af09599270ab16a04ccbbcef395bcb2929607f050478033a84b087a606fc train"
echo "expect 2d5bddf717afb4389510a7d197f26ce5eb7f610aab4b20d6af6e0150de6f2c79 val"

(cd ${HF_397B} && $DL -j ${MODEL_JOBS:-16} -d ${HF_397B} $B/metadata/qwen35-397b-a17b.uri > ${ROOT}/logs/dl-model-${SLURM_JOB_ID}.log 2>&1;
 echo "=== model exit=$? $(date -u)") &

(bash ${ROOT}/scripts/dl_hf.sh Qwen/Qwen3.5-35B-A3B model ${MODELS}/Qwen3.5-35B-A3B > ${ROOT}/logs/dl-35b-${SLURM_JOB_ID}.log 2>&1
 bash ${ROOT}/scripts/dl_hf.sh zhuzilin/dapo-math-17k dataset ${ROOT}/data/dapo-math-17k >> ${ROOT}/logs/dl-35b-${SLURM_JOB_ID}.log 2>&1
 echo "=== smoke inputs exit=$? $(date -u)") &

wget -q -O ${ROOT}/data/r2egym-sifs-x86_64.md5 $B/metadata/r2egym-sifs-x86_64.md5
P=${SIF_JOBS:-32} bash ${ROOT}/scripts/dl_sifs.sh > ${ROOT}/logs/dl-sifs-${SLURM_JOB_ID}.log 2>&1
echo "=== sifs exit=$? $(date -u)"; tail -3 ${ROOT}/logs/dl-sifs-${SLURM_JOB_ID}.log
wait
tail -5 ${ROOT}/logs/dl-model-${SLURM_JOB_ID}.log
du -sh ${HF_397B} ${ROOT}/sifs/images
guard_done
echo "=== done $(date -u)"
