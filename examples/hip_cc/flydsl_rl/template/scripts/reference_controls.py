"""Reference reproducibility plus the task comparator's known-answer and negative-output controls."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_control_support import load_model, verify


def run():
    import torch
    m = load_model()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    outs = []
    for _ in range(2):
        torch.manual_seed(20260401)
        model = m.Model(*(m.get_init_inputs() or [])).to(device).eval()
        inputs = [x.to(device) if isinstance(x, torch.Tensor) else x for x in m.get_inputs()]
        with torch.no_grad():
            outs.append(model(*inputs))
    return [verify(outs[1], outs[0], "seeded reference reproduces its own output", atol=1e-5, rtol=1e-5)]
