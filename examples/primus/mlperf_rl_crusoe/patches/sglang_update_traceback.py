"""Add the traceback to SGLang's "Failed to update parameter online" error, which otherwise names neither the
parameter nor the line that failed. Idempotent; finds the handler by its message."""

import pathlib
import re

ROOT = pathlib.Path("/sgl-workspace/sglang/python/sglang/srt")
MARK = "# miles: traceback on online update failure"

for path in ROOT.rglob("*.py"):
    text = path.read_text()
    if "Failed to update parameter online" not in text or MARK in text:
        continue
    lines = text.split("\n")
    changed = False
    for i, line in enumerate(lines):
        if "Failed to update parameter online" not in line:
            continue
        for j in range(i, min(i + 12, len(lines))):
            m = re.match(r"(\s*)logger\.error\((\w+)\)\s*$", lines[j])
            if m:
                ind, var = m.groups()
                lines[j] = (
                    f'{ind}logger.error({var} + "\\n" + __import__("traceback").format_exc())  {MARK}\n'
                    f"{ind}try:\n"
                    f'{ind}    _nl = [n for n, p in self.get_model().named_parameters() if not hasattr(p, "weight_loader") and not n.startswith("visual.")]\n'
                    f'{ind}    logger.error(f"params without weight_loader ({{len(_nl)}}): {{_nl[:24]}}")\n'
                    f'{ind}    logger.error(f"bucket names: {{[n for n, _ in locals().get(\'named_tensors\', [])][:12]}}")\n'
                    f"{ind}except Exception as _e:\n"
                    f'{ind}    logger.error(f"weight_loader scan failed: {{_e}}")'
                )
                changed = True
                break
    if changed:
        path.write_text("\n".join(lines))
        print(f"sglang update traceback patch: applied to {path}")
    else:
        print(f"sglang update traceback patch: handler in {path} not recognized")
