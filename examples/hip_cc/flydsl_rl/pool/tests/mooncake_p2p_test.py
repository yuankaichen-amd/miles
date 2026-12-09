"""Two-node Mooncake transfer-engine test (pool weight sync, item 1).

One process per GPU on each node. Node 1 (target) registers a GPU buffer; node 0 (initiator) writes a known
byte pattern into it with RDMA, first from its own GPU memory, then from pinned host memory (the trainer's
sender buffers). The target checks every byte. Rendezvous is through files in $RDV (NFS).

  python3 mooncake_p2p_test.py <node_id> <local_rank>
Prints one JSON line per rank: PROBE {...}.
"""

import json
import os
import socket
import subprocess
import sys
import time

import torch

GIB = 1 << 30
SIZE = int(os.environ.get("MC_TEST_BYTES", str(4 * GIB)))
CHUNK = int(os.environ.get("MC_TEST_CHUNK", str(256 << 20)))
REPS = int(os.environ.get("MC_TEST_REPS", "3"))
RDV = os.environ["RDV"]


def routable_ip() -> str:
    iface = os.environ.get("MC_IFACE", "eth0")
    out = subprocess.run(["ip", "-4", "-o", "addr", "show", iface], capture_output=True, text=True).stdout
    return out.split()[3].split("/")[0] if out else socket.gethostbyname(socket.gethostname())


def pattern(n: int, rank: int, device) -> torch.Tensor:
    return ((torch.arange(n, device=device, dtype=torch.int64) * 7 + 13 * rank) % 251).to(torch.uint8)


def wait_for(path: str, timeout: float = 900.0) -> None:
    deadline = time.time() + timeout
    while not os.path.exists(path):
        if time.time() > deadline:
            raise TimeoutError(path)
        time.sleep(0.5)


def main() -> None:
    node, rank = int(sys.argv[1]), int(sys.argv[2])
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    from mooncake.engine import TransferEngine

    nic = os.environ.get("MC_NICS", "").split(",")[rank] if os.environ.get("MC_NICS") else ""
    te = TransferEngine()
    ip = routable_ip()
    t0 = time.time()
    ret = te.initialize(ip, "P2PHANDSHAKE", "rdma", nic)
    assert ret == 0, f"initialize returned {ret}"
    session = f"{ip}:{te.get_rpc_port()}"
    out = {"node": node, "rank": rank, "nic": nic or "auto", "session": session, "init_s": round(time.time() - t0, 2)}

    if node == 1:
        buf = torch.zeros(SIZE, dtype=torch.uint8, device=dev)
        assert te.register_memory(buf.data_ptr(), SIZE) == 0, "GPU register_memory failed"
        with open(f"{RDV}/target_{rank}.json.tmp", "w") as f:
            json.dump({"session": session, "ptr": buf.data_ptr()}, f)
        os.rename(f"{RDV}/target_{rank}.json.tmp", f"{RDV}/target_{rank}.json")
        for phase in ("gpu", "cpu"):
            wait_for(f"{RDV}/done_{phase}_{rank}")
            torch.cuda.synchronize()
            ok = bool(torch.equal(buf, pattern(SIZE, rank + (100 if phase == "cpu" else 0), dev)))
            out[f"verify_{phase}"] = ok
            buf.zero_()
            torch.cuda.synchronize()
            open(f"{RDV}/checked_{phase}_{rank}", "w").close()
    else:
        wait_for(f"{RDV}/target_{rank}.json")
        with open(f"{RDV}/target_{rank}.json") as f:
            target = json.load(f)
        offsets = list(range(0, SIZE, CHUNK))
        lens = [min(CHUNK, SIZE - o) for o in offsets]
        for phase in ("gpu", "cpu"):
            if phase == "gpu":
                src = pattern(SIZE, rank, dev)
                torch.cuda.synchronize()
            else:
                src = pattern(SIZE, rank + 100, dev).cpu().pin_memory()
            t = time.time()
            assert te.register_memory(src.data_ptr(), SIZE) == 0, f"{phase} register_memory failed"
            out[f"register_{phase}_s"] = round(time.time() - t, 2)
            times = []
            for _ in range(REPS):
                t = time.time()
                ret = te.batch_transfer_sync_write(
                    target["session"],
                    [src.data_ptr() + o for o in offsets],
                    [target["ptr"] + o for o in offsets],
                    lens,
                )
                assert ret == 0, f"{phase} batch_transfer_sync_write returned {ret}"
                times.append(time.time() - t)
            out[f"{phase}_GBps"] = round(SIZE / 1e9 / min(times), 2)
            out[f"{phase}_times_s"] = [round(x, 3) for x in times]
            open(f"{RDV}/done_{phase}_{rank}", "w").close()
            wait_for(f"{RDV}/checked_{phase}_{rank}")
            te.unregister_memory(src.data_ptr())
            del src
    print("PROBE " + json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
