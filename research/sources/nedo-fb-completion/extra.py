"""Cold starts on the exact same enjade SOC-FB worlds for each frozen network."""

import sys, math
from pathlib import Path
import torch
from training.nedo_fb import fb
from training.nedo_fb import validate
from training.nedo_fb.model import load_eval


class Reference(torch.nn.Module):
    def __init__(self, weights):
        super().__init__()
        sys.path.insert(0, str(Path.home() / "Documents/nedo-official"))
        sys.path.append(str(Path("../official_repro/deps").resolve()))
        from nedo.nn import LearnedOptimizer

        ck = torch.load(weights, map_location="cpu", weights_only=True)
        self.net = LearnedOptimizer(**ck["config"]["network"])
        self.net.load_state_dict(ck["network"], strict=True)

    def initial_history(self, x):
        # The evaluator resets history to zeros. A flag restores the cold log scale.
        return x.new_zeros(*x.shape[:-1], 10)

    def forward(self, *, gradient, history, pinned, graph, **kwargs):
        from nedo.state import History

        hist = History(
            history[..., :3],
            history[..., 3:6],
            torch.where(
                history[:, :1, 9:] > 0,
                history[:, :1, 6:9],
                math.log(self.net.initial_scale),
            ),
        )
        d, h = self.net(gradient=gradient, history=hist, pinned=pinned, graph=graph)
        self.h = h
        return d

    def commit(self, history, gradient, applied, accepted, pinned):
        h = self.h
        return torch.cat(
            [
                h.last_gradient,
                applied,
                h.log_scale.expand_as(applied),
                torch.ones_like(applied[..., :1]),
            ],
            -1,
        )


def evaluate(run, tag, step):
    dst = Path(run) / tag
    if tag.startswith("two_head"):
        weights = (
            Path("../nedo-fb-natural-schur-soc-500k") / "run" / f"weights_{step:06d}.pt"
        )
        model = Reference(weights).cuda().eval()
    else:
        weights = Path(run) / "run" / f"weights_{step:06d}.pt"
        model, _ = load_eval(weights)
    if "@" in tag:
        gamma = float(tag.split("@")[1])
        forward=model.forward
        model.forward=lambda **kw:forward(**kw)*gamma
    validate.load_eval = lambda path, legacy=False: (model, step)
    for seed in (317, 7421, 2511):
        path = dst if seed == 317 else dst / f"seed{seed}"
        name = path / f"{step:06d}.json"
        if not name.exists():
            validate.evaluate(weights, name, seed=seed, ablation=tag)


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(
        (3 << 30) / torch.cuda.get_device_properties(0).total_memory
    )
    with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):
        evaluate(sys.argv[1], sys.argv[2], int(sys.argv[3]))
