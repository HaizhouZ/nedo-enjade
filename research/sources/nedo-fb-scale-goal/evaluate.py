import sys
import os
from pathlib import Path
from training.nedo_fb.validate import evaluate, fb
from training.nedo_fb.protocol import CONFIG

model = sys.argv[1]
legacy = model == "legacy"
base = os.getenv("BASE_PROBE", model)
assert CONFIG.probe == ("plain" if legacy else base)
seed = int(os.getenv("TEST_SEED", "317"))
init = os.getenv("INIT_ONLY") == "1"
folder = Path(model)
iterations = int(os.getenv("CHECK_OUTERS", str(CONFIG.eval_iterations)))
if iterations != CONFIG.eval_iterations:
    folder /= f"long{iterations}"
if seed != 317:
    folder = folder / f"seed{seed}"
weights = Path("legacy.pt") if legacy else Path(model) / "run/weights_006000.pt"
if model in ("strain", "frozen", "nohist", "constant"):
    weights = Path("robustlocal/run/weights_006000.pt")
if model == "cutmsg":
    weights = Path("vlog/run/weights_006000.pt")
with fb.gpu.stream(fb.gpu.Stream(handle=fb.torch.cuda.current_stream().cuda_stream)):
    for rate in map(int, sys.argv[2:]):
        path = folder / f"hz{rate}.json"
        if not path.exists():
            evaluate(
                weights,
                path,
                hz=rate,
                legacy=legacy,
                seed=seed,
                init=init,
                strain=model == "strain",
                cutmsg=model == "cutmsg",
                ablation=model if model in ("frozen", "nohist", "constant") else "",
            )
