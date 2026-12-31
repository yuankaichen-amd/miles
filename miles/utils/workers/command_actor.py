import logging
import os
import shlex
import socket
import subprocess
import threading
import time
import urllib.request

from miles.utils import observers
from miles.utils.misc import NodeProbeMixin
from miles.utils.test_utils.fault_injector.actions.base import FaultHookResources
from miles.utils.test_utils.fault_injector.controller import FaultHookCommand, fault_hook_controller
from miles.utils.test_utils.fault_injector.models import FaultHookRecord
from miles.utils.workers import process_utils

logger = logging.getLogger(__name__)


class CommandActor(NodeProbeMixin):
    def __init__(self) -> None:
        self._process: subprocess.Popen | None = None
        self._shutting_down = False

    def run(self, cmd: str, envs: dict[str, str], gpu_ids: list[int]) -> None:
        """``gpu_ids`` are the physical GPUs the command runs on, which it may not see through CUDA_VISIBLE_DEVICES."""
        assert self._process is None, "CommandActor.run can only be called once"
        observers.start_process("command", gpus=lambda: gpu_ids)

        logger.info(f"CommandActor launches subprocess cmd={cmd!r} env_names={sorted(envs)}")
        log_path = _sglang_log_path(cmd)
        self._process = process_utils.launch_bound_subprocess(["/bin/sh", "-c", cmd], envs=envs, log_path=log_path)
        if log_path is not None:
            logger.info(f"CommandActor also logs the SGLang server to {log_path}")
            threading.Thread(target=_append_forward_seconds, args=(cmd, log_path), daemon=True).start()
        fault_hook_controller.configure(resources=FaultHookResources(managed_process=self._process))

        threading.Thread(target=self._babysit, args=(self._process,), daemon=True).start()

    def shutdown(self) -> None:
        if self._process is None:
            return

        self._shutting_down = True
        process_utils.terminate_process_tree(self._process)

    def report_process_end(self) -> None:
        observers.Observers().end_process()

    def kill_subprocess(self) -> None:
        assert self._process is not None, "CommandActor has no subprocess to kill"
        process_utils.kill_process_tree(self._process)

    def control_fault_hook(self, command: FaultHookCommand) -> FaultHookRecord:
        assert self._process is not None, "CommandActor has no subprocess to inject a fault into"
        return fault_hook_controller.apply(command)

    def _babysit(self, process: subprocess.Popen) -> None:
        returncode = process.wait()

        if self._shutting_down:
            logger.info(f"CommandActor subprocess exited with returncode={returncode} during shutdown")
            return

        logger.info(f"CommandActor exits since its subprocess exited with returncode={returncode}")
        # Popen reports a signal death as -signal; exit 128+signal, as a shell reports it.
        os._exit(128 - returncode if returncode < 0 else returncode)


# MILES_SGLANG_LOG_DIR gives each SGLang server a log file of its own, which Ray's cross-process log dedup cannot
# collapse, and appends the server's GPU forward seconds per batch category (prefill, decode, ...) to it every
# MILES_SGLANG_METRICS_INTERVAL seconds, from /metrics (SGLANG_ENABLE_METRICS_DEVICE_TIMER=1 fills them).
_FORWARD_SECONDS_METRIC = "sglang:forward_execution_seconds_total"


def _sglang_log_path(cmd: str) -> str | None:
    if not (log_dir := os.environ.get("MILES_SGLANG_LOG_DIR")) or "sglang.launch_server" not in cmd:
        return None
    os.makedirs(log_dir, exist_ok=True)
    return os.path.join(log_dir, f"sglang-{socket.gethostname()}-{_launch_arg(cmd, '--port')}.log")


def _launch_arg(cmd: str, name: str) -> str | None:
    argv = shlex.split(cmd)
    return argv[argv.index(name) + 1] if name in argv else None


def _append_forward_seconds(cmd: str, log_path: str) -> None:
    url = f"http://{_launch_arg(cmd, '--host')}:{_launch_arg(cmd, '--port')}/metrics"
    interval = float(os.environ.get("MILES_SGLANG_METRICS_INTERVAL", "60"))
    # The server is on this node; a proxy from the environment cannot reach it.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    while True:
        time.sleep(interval)
        try:
            with opener.open(url, timeout=10) as reply:
                text = reply.read().decode()
            lines = [line for line in text.splitlines() if line.startswith(_FORWARD_SECONDS_METRIC)]
        except Exception:
            continue
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        try:
            with open(log_path, "a") as log:
                log.writelines(f"[{stamp} miles-metrics] {line}\n" for line in lines)
        except OSError as error:
            logger.warning(f"Appending forward seconds to {log_path} failed ({error}); trying again next interval")
