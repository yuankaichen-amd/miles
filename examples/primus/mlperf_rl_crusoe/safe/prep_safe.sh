#!/bin/bash
# One-time preparation on NFS for the Primus-SaFE runs (safe_entry.sh). Runs on a Crusoe compute node's host, where
# Docker, Apptainer and the host ionic library are, as one step of prep_safe.sbatch; never on a login node.
# Idempotent: archives and files that already exist are kept, so a rerun only fills in what is missing.
#   1. $ROOT/safe/baseline-env.sh: the image's own NCCL/RCCL/HSA/HIP/GLOO env, which the Slurm container starts from
#      and safe_entry.sh restores over SaFE's pod defaults.
#   2. $ROOT/safe/host-libs/libionic.so.1.*: this host's ionic library, which start_container.sh binds over the image's.
#   3. $ROOT/work/tools/docker-cli/docker: a static Docker CLI for Gym in the pods (SaFE gives only the endpoint).
#   4. Checks that the Gym venv ($ROOT/work/gym-ref/.venv) runs inside the image, as it must in the pods.
#   5. $ROOT/sif-docker/mlperf-swe-sif_<sha1(basename sif)[:24]>.tar.gz: `docker save` of each R2E-Gym task image,
#      imported from its SIF by swe/sif2docker.sh under the tag gym_swe_agents_docker_sandbox.patch computes, for every
#      val task and the first SAFE_PREP_TRAIN_N (640) train prompts in order (the curriculum is not shuffled; 10 steps
#      use 320, the rest is margin for dynamic sampling). manifest.tsv lists them.
#   6. $ROOT/safe/smoke-task: one converted image tag for the smoke test; $ROOT/safe/prep-report.txt: a summary.
# env: SAFE_PREP_TRAIN_N (640), SAFE_PREP_PAR (12 conversions at once), DOCKER_CLI_VERSION (27.5.1)
set -uo pipefail
ulimit -Su "$(ulimit -Hu)" 2>/dev/null || true
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../env.sh"
R=$ROOT; D=$R/sif-docker; O=$R/safe; G=$R/work/gym-ref
mkdir -p $D $O/host-libs $R/work/tools/docker-cli $R/logs
exec > >(tee -a $R/logs/safe-prep-${SLURM_JOB_ID:-manual}.log) 2>&1
echo "=== prep $(date -u) on $(hostname -s), miles $(git -C $MILES_DIR rev-parse --short HEAD), image $IMAGE"
df -h $R | tail -1
fail=0

# The run image on this host, as start_container.sh gets it.
IMAGE_TAR=${IMAGE_TAR:-${ROOT}/images/$(tr '/:' '_' <<<"${IMAGE#*/}").tar.zst}
if ! docker image inspect $IMAGE >/dev/null 2>&1 && ! docker pull -q $IMAGE >/dev/null 2>&1; then
  [ -f "$IMAGE_TAR" ] || { echo "!!! no $IMAGE: pull failed and $IMAGE_TAR is missing"; exit 1; }
  zstd -dc -T8 "$IMAGE_TAR" | docker load -q >/dev/null || exit 1
fi

echo "=== 1. baseline env"
docker run --rm --entrypoint env $IMAGE | grep -E '^(NCCL|RCCL|HSA|HIP|GLOO)_[A-Za-z0-9_]*=' | sort |
  while IFS='=' read -r k v; do printf 'export %s=%q\n' "$k" "$v"; done > $O/baseline-env.sh.tmp
if [ -s $O/baseline-env.sh.tmp ]; then mv $O/baseline-env.sh.tmp $O/baseline-env.sh; cat $O/baseline-env.sh
else echo "!!! the image sets no NCCL/HSA env; expected at least NCCL_MIN_NCHANNELS"; fail=1; fi

echo "=== 2. host ionic library"
HOST_IONIC=$(readlink -f /usr/lib/x86_64-linux-gnu/libionic.so.1 2>/dev/null || true)
if [ -f "$HOST_IONIC" ]; then cp -f "$HOST_IONIC" $O/host-libs/ && echo "host: $(basename $HOST_IONIC)"
else echo "!!! no host libionic"; fail=1; fi
echo "ionic driver: $(cat /sys/module/ionic/version 2>/dev/null || modinfo -F version ionic 2>/dev/null || echo unknown)"
echo "image: $(docker run --rm --entrypoint readlink $IMAGE -f /usr/lib/x86_64-linux-gnu/libionic.so.1)"
ls -l $O/host-libs/

echo "=== 3. Docker CLI"
CLI=$R/work/tools/docker-cli/docker
if [ ! -x $CLI ]; then
  t=$(mktemp -d)
  curl -fsSL https://download.docker.com/linux/static/stable/x86_64/docker-${DOCKER_CLI_VERSION:-27.5.1}.tgz \
    | tar -xz -C $t docker/docker && mv $t/docker/docker $CLI
  rm -rf $t
fi
docker run --rm -v $R:$R --entrypoint sh $IMAGE -c \
  "$CLI --version && echo 'in the image: '\$(for c in docker zstd pigz curl git; do command -v \$c >/dev/null && printf '%s ' \$c; done)" \
  || { echo "!!! the Docker CLI does not run in the image"; fail=1; }

echo "=== 4. Gym venv in the image"
echo "venv python: $(readlink -f $G/.venv/bin/python)"
docker run --rm -v $R:$R --entrypoint sh $IMAGE -c "$G/.venv/bin/python -c 'import sys; print(sys.version)' && $G/.venv/bin/ray --version" \
  || { echo "!!! $G/.venv does not run inside the image; the pods need a venv on NFS that does"; fail=1; }

echo "=== 5. task images"
docker run --rm -i -v $R:$R --entrypoint python3 $IMAGE - "$R" "${SAFE_PREP_TRAIN_N:-640}" > $D/tasks.txt <<'EOF'
import json, sys
R, n_train = sys.argv[1], int(sys.argv[2])

def instance_id(rec):
    stack = [rec]
    while stack:
        x = stack.pop()
        if isinstance(x, dict):
            if isinstance(x.get("instance_id"), str):
                return x["instance_id"]
            stack.extend(x.values())
        elif isinstance(x, list):
            stack.extend(x)
        elif isinstance(x, str) and x[:1] == "{" and "instance_id" in x:
            try:
                stack.append(json.loads(x))
            except ValueError:
                pass
    return None

seen = set()
for split, path, limit in (("val", f"{R}/data/swe/r2e_easy_val_miles.jsonl", None),
                           ("train", f"{R}/data/swe/r2e_easy_train_miles.jsonl", n_train)):
    with open(path) as f:
        for i, line in enumerate(f):
            if limit is not None and i >= limit:
                break
            rec = json.loads(line)
            iid = instance_id(rec)
            if iid is None:
                sys.exit(f"no instance_id in {path} line {i + 1}, keys {list(rec)}")
            if iid not in seen:
                seen.add(iid)
                print(split, iid)
EOF
[ -s $D/tasks.txt ] || { echo "!!! no tasks read from the SWE data"; exit 1; }
echo "$(wc -l < $D/tasks.txt) tasks: $(grep -c '^val ' $D/tasks.txt) val, $(grep -c '^train ' $D/tasks.txt) train"
GZ="gzip -3"; command -v pigz >/dev/null && GZ="pigz -3 -p 4"
export R D SCRIPTS GZ
conv() {  # <split> <instance_id>: one line of manifest.tsv
  local sif=$R/sifs/images/$2.sif h img out
  h=$(printf '%s' "$2.sif" | sha1sum | cut -c1-24); img=mlperf-swe-sif:$h; out=$D/mlperf-swe-sif_$h.tar.gz
  if [ -s $out ]; then echo -e "$1\t$2\t$img\t$out\tkept"; return; fi
  if [ ! -f $sif ]; then echo -e "$1\t$2\t$img\t-\tNO_SIF"; return; fi
  if bash $SCRIPTS/swe/sif2docker.sh $sif $img >/dev/null && docker save $img | $GZ > $out.tmp.$$ && mv $out.tmp.$$ $out; then
    echo -e "$1\t$2\t$img\t$out\tnew"
  else
    rm -f $out.tmp.$$; echo -e "$1\t$2\t$img\t-\tFAILED"
  fi
}
export -f conv
t0=$(date +%s)
xargs -P ${SAFE_PREP_PAR:-12} -L 1 bash -c 'conv "$@"' _ < $D/tasks.txt > $D/manifest.tsv.tmp
sort -k1,1r -k2,2 $D/manifest.tsv.tmp > $D/manifest.tsv && rm -f $D/manifest.tsv.tmp
echo "converted in $(( $(date +%s) - t0 )) s: $(cut -f5 $D/manifest.tsv | sort | uniq -c | tr '\n' ' ')"
awk -F'\t' '$5 == "FAILED" || $5 == "NO_SIF"' $D/manifest.tsv | head -20
awk -F'\t' '$1 == "val" && ($5 == "FAILED" || $5 == "NO_SIF")' $D/manifest.tsv | grep -q . && { echo "!!! val tasks missing"; fail=1; }
awk -F'\t' '$5 == "FAILED"' $D/manifest.tsv | grep -q . && fail=1
du -sh $D

echo "=== 6. smoke task"
awk -F'\t' '$1 == "val" && $4 != "-" {print $3; exit}' $D/manifest.tsv > $O/smoke-task
echo "smoke task image: $(cat $O/smoke-task)"
[ -s $O/smoke-task ] || fail=1

{
  echo "prep $(date -u) job ${SLURM_JOB_ID:-manual} on $(hostname -s), miles $(git -C $MILES_DIR rev-parse --short HEAD)"
  echo "baseline-env.sh: $(wc -l < $O/baseline-env.sh 2>/dev/null) variables"
  echo "host libionic: $(ls $O/host-libs/)"
  echo "docker cli: $($CLI --version 2>/dev/null)"
  echo "task images: $(cut -f5 $D/manifest.tsv | sort | uniq -c | tr '\n' ' '), $(du -sh $D | cut -f1) in $D"
  echo "smoke task: $(cat $O/smoke-task)"
  echo "result: $([ $fail = 0 ] && echo OK || echo FAILED)"
} | tee $O/prep-report.txt
exit $fail
