#!/usr/bin/env bash
# Start (or stop) the aka_flydsl executor on one Crusoe MI355X node, in a ROCm PyTorch runtime with FlyDSL 0.3.2.
#
#   IMAGE=<rocm torch image> AKA=<AKA 755f8e17 checkout> TOKEN_FILE=<0600 token> \
#     [FLYDSL_WHEEL=<flydsl-0.3.2-cp3XX...whl>] [PORT=18300] [GPUS=0,...,7] serve_node.sh start|stop|qualify OUT.jsonl
#
# The container is named aka-flydsl-$USER so stop never touches anyone else's. qualify runs the 62 single-GPU
# baselines through compile, correctness and a B C C B timing and appends {task_id, ok, ...} rows to OUT.jsonl.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
name=aka-flydsl-${USER}
PORT=${PORT:-18300}
GPUS=${GPUS:-0,1,2,3,4,5,6,7}
mode=${1:?start, stop or qualify}

if [ "$mode" = stop ]; then
  docker rm -f "$name" >/dev/null 2>&1 && echo "stopped $name" || echo "$name not running"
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
gpu=(--device=/dev/kfd --device=/dev/dri --group-add video --security-opt seccomp=unconfined --ipc=host --shm-size 32g)
envs=(-e AKA="$AKA" -e FLYDSL_WHEEL="${FLYDSL_WHEEL:-}" -e TMPDIR=/tmp -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1)
token=/run/akaf-token/$(basename "$TOKEN_FILE")

case "$mode" in
  start)
    docker rm -f "$name" >/dev/null 2>&1 || true
    docker run -d --name "$name" --network host --restart no "${gpu[@]}" "${mounts[@]}" "${envs[@]}" "$IMAGE" \
      bash -c "$setup exec python3 $here/executor.py serve --aka \$AKA --port $PORT --gpus $GPUS --token-file $token"
    echo "started $name on :$PORT; logs: docker logs -f $name"
    ;;
  qualify)
    out=${2:?qualify OUT.jsonl}
    mkdir -p "$(dirname "$out")"
    docker run --rm --name "$name-qualify" --network host "${gpu[@]}" "${mounts[@]}" "${envs[@]}" \
      -v "$(cd "$(dirname "$out")" && pwd):/run/akaf-out" "$IMAGE" \
      bash -c "$setup exec python3 $here/executor.py qualify --aka \$AKA --gpus $GPUS --out /run/akaf-out/$(basename "$out")"
    ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
