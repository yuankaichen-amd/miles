#!/bin/bash
# Run inside the run container before (re)starting Ray: stop leftovers from an earlier launch in the same container.
ray stop --force >/dev/null 2>&1 || true
pkill -9 -f sglang.launch_server >/dev/null 2>&1 || true
pkill -9 -f "miles.router" >/dev/null 2>&1 || true
pkill -9 -f "train_async.py|train.py" >/dev/null 2>&1 || true
rm -rf /tmp/ray/session_* 2>/dev/null || true
true
