#!/usr/bin/env bash
# Start (or stop) the aka_flydsl executor on one Crusoe MI355X node, in a ROCm PyTorch runtime with FlyDSL 0.3.2.
#
#   IMAGE=<rocm torch image> AKA=<AKA 755f8e17 checkout> TOKEN_FILE=<0600 token> \
#     [FLYDSL_WHEEL=<flydsl-0.3.2-cp3XX...whl>] [PORT=18300] [GPUS=0,...,7] [GPU_SHARE=1] [V2_ROOTS="<dir> ..."] \
#     serve_node.sh start|stop|qualify OUT.jsonl [--tasks ID ...]
#
# The container is named aka-flydsl-$USER so stop never touches anyone else's. qualify runs the 62 single-GPU
# baselines through compile, correctness and a B C C B timing and appends {task_id, ok, ...} rows to OUT.jsonl.
# V2_ROOTS are schema-v2 task exports (each with an AKA_COMMIT file), mounted read-only and passed as --v2-root.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
name=aka-flydsl-${USER}
PORT=${PORT:-18300}
GPUS=${GPUS:-0,1,2,3,4,5,6,7}
RUN_DIR=${RUN_DIR:-/tmp/akaf-run-${USER}}
RUN_MEMORY=${RUN_MEMORY:-512g}
mode=${1:?start, stop or qualify}

if [ "$mode" = stop ]; then
  docker rm -f "$name" >/dev/null 2>&1 && echo "stopped $name" || echo "$name not running"
  docker rm -f "$name-run" >/dev/null 2>&1 && echo "stopped $name-run" || echo "$name-run not running"
  exit 0
fi
: "${IMAGE:?}" "${AKA:?}" "${TOKEN_FILE:?}"
[ -f "$AKA/AKA_COMMIT" ] || git -C "$AKA" rev-parse HEAD >/dev/null

setup='set -e; export PYTHONPATH=$AKA; '
if [ -n "${FLYDSL_WHEEL:-}" ]; then
  setup+='python3 -m pip install --quiet --no-deps --no-index --target /tmp/akaf-site "$FLYDSL_WHEEL"; '
  setup+='export PYTHONPATH=/tmp/akaf-site:$AKA; '
fi
setup+='python3 -c "import flydsl, torch; v = getattr(flydsl, \"__version__\", \"?\"); '
setup+='print(\"flydsl\", v, \"torch\", torch.__version__, \"gpus\", torch.cuda.device_count()); '
setup+='assert v.startswith(\"0.3.2\"), v"; '

mounts=(-v "$AKA:$AKA:ro" -v "$here:$here:ro" -v "$(dirname "$TOKEN_FILE"):/run/akaf-token:ro")
[ -n "${FLYDSL_WHEEL:-}" ] && mounts+=(-v "$(dirname "$FLYDSL_WHEEL"):$(dirname "$FLYDSL_WHEEL"):ro")
roots=""
for root in ${V2_ROOTS:-}; do
  [ -f "$root/AKA_COMMIT" ] || { echo "V2_ROOTS: $root has no AKA_COMMIT" >&2; exit 2; }
  mounts+=(-v "$root:$root:ro")
  roots+=" --v2-root $root"
done
gpu=(--device=/dev/kfd --device=/dev/dri --group-add video --security-opt seccomp=unconfined --ipc=host --shm-size 32g)
envs=(-e AKA="$AKA" -e FLYDSL_WHEEL="${FLYDSL_WHEEL:-}" -e TMPDIR=/tmp -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1)
token=/run/akaf-token/$(basename "$TOKEN_FILE")

case "$mode" in
  start)
    docker rm -f "$name" "$name-run" >/dev/null 2>&1 || true
    # /run commands execute in a sidecar with no network and no token mount; the executor reaches it through a
    # unix socket in RUN_DIR (node-local), where it also writes the run workspaces.
    mkdir -p "$RUN_DIR"
    run_mounts=(-v "$AKA:$AKA:ro" -v "$here:$here:ro" -v "$RUN_DIR:/run/akaf-run")
    for root in ${V2_ROOTS:-}; do run_mounts+=(-v "$root:$root:ro"); done
    docker run -d --name "$name-run" --network none --init --restart no --pids-limit 16384 --memory "$RUN_MEMORY" \
      --device=/dev/kfd --device=/dev/dri --group-add video --security-opt seccomp=unconfined --shm-size 64g \
      "${run_mounts[@]}" "${envs[@]}" "$IMAGE" \
      bash -c "$setup exec python3 $here/executor.py runner --run-dir /run/akaf-run"
    docker run -d --name "$name" --network host --restart no "${gpu[@]}" "${mounts[@]}" -v "$RUN_DIR:/run/akaf-run" \
      "${envs[@]}" "$IMAGE" \
      bash -c "$setup exec python3 $here/executor.py serve --aka \$AKA$roots --port $PORT --gpus $GPUS --gpu-share ${GPU_SHARE:-1} --token-file $token --run-dir /run/akaf-run"
    echo "started $name on :$PORT and $name-run (no network); logs: docker logs -f $name / $name-run"
    ;;
  qualify)
    out=${2:?qualify OUT.jsonl}
    mkdir -p "$(dirname "$out")"
    docker run --rm --name "$name-qualify" --network host "${gpu[@]}" "${mounts[@]}" "${envs[@]}" \
      -v "$(cd "$(dirname "$out")" && pwd):/run/akaf-out" "$IMAGE" \
      bash -c "$setup exec python3 $here/executor.py qualify --aka \$AKA$roots --gpus $GPUS --out /run/akaf-out/$(basename "$out") ${*:3}"
    ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
