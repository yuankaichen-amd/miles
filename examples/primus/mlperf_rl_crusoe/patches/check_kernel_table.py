"""check_kernel_table.py <tuned_fmoe.csv>...: refuse aiter MoE kernel tables with a kernel that computes wrong results.

aiter's gemm_moe_tune.py accepts a kernel up to 10% away from its reference (--errRatio 0.1) and records the error in
err1 and err2. One recorded at 5-6% gave garbage at 33-1024 tokens in Qwen3.5-397B; correct ones are at 0.0-0.1%."""

import csv
import sys

MAX_ERROR_PERCENT = 0.5


def bad_rows(path):
    with open(path) as f:
        for row in csv.DictReader(f):
            for stage in "12":
                if not float(row[f"err{stage}"].rstrip("%")) <= MAX_ERROR_PERCENT:
                    kernel, error = row[f"kernelName{stage}"], row[f"err{stage}"]
                    yield f"{path}: {row['token']} tokens, {row['expert']} experts: {kernel} has error {error}"


def check(*paths):
    bad = [line for path in paths for line in bad_rows(path)]
    if bad:
        sys.exit("\n".join([*bad, f"kernel table refused: the limit is {MAX_ERROR_PERCENT}%"]))


if __name__ == "__main__":
    check(*sys.argv[1:])
    print(f"{len(sys.argv) - 1} kernel tables within {MAX_ERROR_PERCENT}%")
