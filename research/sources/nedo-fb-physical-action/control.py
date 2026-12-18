"""Three controls for the learned proposal. Use one fresh runtime per validation."""

from pathlib import Path
import os
import sys
from dataclasses import replace
from training.nedo_fb import fb, validate
from training.nedo_fb.model import load_eval
from training.nedo_fb.soc import Operator

torch = fb.torch
old = Operator.probes
mode = sys.argv[1]
assert mode in ["reference_direct_first", "reference_smcg", "ablated_direct"]


def check(self, world, previous, probe):
    before = world.force()
    res = old(self, world, previous, "block" if mode == "ablated_direct" else probe)
    torch.maximum(error, (world.force() - before).abs().max(), out=error)
    return res


Operator.probes = check
with (
    fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)),
    torch.no_grad(),
):
    error = torch.zeros((), device="cuda")
    net, step = load_eval("action/run/weights_006000.pt")
    if mode.startswith("reference"):
        net.direction_head[-1].weight.zero_()
        net.direction_head[-1].bias.zero_()
    validate.load_eval = lambda path: (net, step)
    os.environ["SMCG_EVAL_DIRECT"] = str(int("direct" in mode))
    if mode == "reference_direct_first":
        validate.CONFIG = replace(validate.CONFIG, eval_iterations=1)
    validate.evaluate(None, Path(mode + ".json"))
    print("max absolute pre/post assembly RHS change", float(error))
