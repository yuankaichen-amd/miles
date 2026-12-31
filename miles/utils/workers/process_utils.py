import atexit
import logging
import os
import signal
import subprocess
import sys
import threading

logger = logging.getLogger(__name__)

_TRAMPOLINE_MODULE = "miles.utils.workers.process_trampoline"


def launch_bound_subprocess(
    argv: list[str], *, envs: dict[str, str], log_path: str | None = None
) -> subprocess.Popen:
    """``log_path`` also appends the subprocess's stdout and stderr to that file, besides this process's stdout."""
    process = subprocess.Popen(
        [sys.executable, "-m", _TRAMPOLINE_MODULE, str(os.getpid()), *argv],
        env={**os.environ, **envs},
        start_new_session=True,
        **({"stdout": subprocess.PIPE, "stderr": subprocess.STDOUT} if log_path is not None else {}),
    )
    atexit.register(terminate_process_tree, process)
    if log_path is not None:
        threading.Thread(target=_tee_output, args=(process.stdout, log_path), daemon=True).start()
    return process


def _tee_output(source, log_path: str) -> None:
    # The subprocess blocks once the pipe fills, so a failing log file must not stop the reading. A full shared
    # file system fails writes only for a while: lines that fail to write are dropped from the file (they still
    # reach stdout), and each later line tries the file again.
    try:
        log = open(log_path, "ab", buffering=0)
    except OSError as error:
        logger.warning(f"Cannot open {log_path} ({error}); trying again with each line")
        log = None
    skipped = 0
    for line in source:
        os.write(1, line)
        try:
            if log is None:
                log = open(log_path, "ab", buffering=0)
            log.write(line)
        except OSError as error:
            if skipped == 0:
                logger.warning(f"Writing {log_path} failed ({error}); skipping lines until writing works again")
            skipped += 1
            continue
        if skipped:
            logger.warning(f"Writing {log_path} works again; {skipped} lines went to stdout only")
            skipped = 0


def terminate_process_tree(process: subprocess.Popen, *, sigkill_timeout: float = 5.0) -> None:
    _signal_process_group(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=sigkill_timeout)
    except subprocess.TimeoutExpired:
        logger.warning(
            "Process %d did not exit within %.1fs after SIGTERM; escalating to SIGKILL", process.pid, sigkill_timeout
        )
    _signal_process_group(process.pid, signal.SIGKILL)
    process.wait()


def signal_process_tree(process: subprocess.Popen, signum: signal.Signals) -> None:
    _signal_process_group(process.pid, signum)


def kill_process_tree(process: subprocess.Popen) -> None:
    _signal_process_group(process.pid, signal.SIGKILL)


def kill_process(process: subprocess.Popen) -> None:
    try:
        os.kill(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _signal_process_group(process_group_id: int, signal_number: int) -> None:
    try:
        os.killpg(process_group_id, signal_number)
    except ProcessLookupError:
        pass
