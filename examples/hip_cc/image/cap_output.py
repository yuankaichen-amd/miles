#!/usr/bin/env python3
"""cap-output: Claude Code's CLAUDE_CODE_SHELL_PREFIX in the rollout container.

Claude Code calls it with one argument, the full shell command of a Bash tool call. It runs the command with
stdout and stderr merged into a file and passes the output through unchanged when it is at most aka-eval's
OUTPUT_CAP characters; a longer output is printed as its head and tail, and the full text is saved under
/workspace/aka-out/ with its path in the printed note. Claude Code's own limit for a longer result
(BASH_MAX_OUTPUT_LENGTH) would keep only a 2 KB head and put the file outside the workspace. The exit code is the
command's.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
from importlib.machinery import SourceFileLoader
from importlib.util import module_from_spec, spec_from_loader
from pathlib import Path

AKA_EVAL = Path(os.environ.get("CC_AKA_EVAL", "/opt/cc/bin/aka-eval"))


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: cap-output COMMAND", file=sys.stderr)
        return 2
    loader = SourceFileLoader("aka_eval", str(AKA_EVAL))
    aka_eval = module_from_spec(spec_from_loader("aka_eval", loader))
    loader.exec_module(aka_eval)
    with tempfile.TemporaryFile(dir=os.environ.get("TMPDIR", "/tmp")) as out:
        proc = subprocess.Popen(["/bin/bash", "-c", argv[0]], stdin=subprocess.DEVNULL, stdout=out,
                                stderr=subprocess.STDOUT)

        def forward(signum, _frame):
            proc.send_signal(signum)

        for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(signum, forward)
        code = proc.wait()
        out.seek(0)
        text = out.read().decode("utf-8", errors="replace")
    sys.stdout.write(aka_eval.cap_output("bash", text))
    sys.stdout.flush()
    return code if code >= 0 else 128 - code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
