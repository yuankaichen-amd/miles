#!/bin/bash
# Read-only inspection of the training image for the step-time work.
M=/root/Megatron-LM/megatron/core/dist_checkpointing
echo "== debug_time decorators"; grep -rn "@debug_time\|def debug_time" $M | head -30
echo "== load knobs"; grep -rn "thread_count\|num_threads\|fully_parallel_load\|FullyParallelLoad" $M/strategies/torch.py $M/strategies/fully_parallel.py 2>/dev/null | head -20
echo "== megatron ckpt args"; grep -n "ckpt-fully-parallel-load\|ckpt-assume-constant\|async-save\|dist-ckpt-" /root/Megatron-LM/megatron/training/arguments.py | head -20
echo "== tools"; which py-spy || pip list 2>/dev/null | grep -i spy; python3 -c "import mooncake, os; print('mooncake', os.path.dirname(mooncake.__file__))" 2>&1 | tail -1
pip list 2>/dev/null | grep -iE "mooncake|triton|^torch |flash-linear|fla "
python3 - <<'PY'
import triton, inspect, triton.knobs as k
print("triton", triton.__version__)
src = inspect.getsource(k)
print([l.strip() for l in src.splitlines() if "autotun" in l.lower()][:10])
PY
echo "== mooncake libs"; python3 -c "import mooncake.engine as e; print(e.__file__)" 2>&1 | tail -1
find / -xdev -name "libtransfer_engine*.so" -o -xdev -name "*mooncake*.so" 2>/dev/null | head
echo "== sglang fork remote-instance endpoints"; S=/home/yuankach/Miles-Primus/sglang-yk/python/sglang
grep -rn "remote_instance\|get_remote_instance_transfer_engine_info\|transfer_engine" $S/srt/entrypoints/http_server.py 2>/dev/null | head -10
grep -rln "RemoteInstance\|remote_instance_weight_loader" $S/srt | head -10
