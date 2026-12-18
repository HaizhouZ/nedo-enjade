"""The serialised protocol is part of the model, including non-parametric operations."""

from dataclasses import asdict, dataclass
from pathlib import Path
import os
import torch


@dataclass(frozen=True)
class Protocol:
    version: str = "nedo-fb-smcg-short-v1"
    objective: str = "frozen-schur-increment+post-trial-soc-fb+alpha-error-squared"
    penalty: float = float(os.environ["SMCG_PENALTY"])
    features: str = "current-rms,previous-rms-shared,previous-actual-update-over-1e-4"
    heads: str = "linear-displacement-1e-4+unbounded-smcg"
    backward: str = "per-sample-l2-per-head"
    optimizer: str = "torch-muon-adamw"
    width: int = 96
    depth: int = 1
    initial_scale: float = 1e-4
    seed: int = 317
    hz: int = 300
    batch_size: int = 8
    steps: int = 500000
    lr_start: float = 1e-4
    lr_end: float = 1e-7
    weight_decay: float = 1e-6
    iteration_budgets: tuple = (10, 20, 30)
    horizons: tuple = (1, 2, 4, 8, 16, 32, 64, 128)
    horizon_unlock_steps: int = 5000
    horizon_max_active: int = 6
    eval_iterations: int = 15
    save_every: int = 10000
    validate_every: int = 50000
    log_every: int = 100

    def active_horizons(self, step):
        count = min(1 + step // self.horizon_unlock_steps, len(self.horizons))
        return self.horizons[max(0, count - self.horizon_max_active) : count]

    def metadata(self):
        # Round-trip through JSON so the manifest and checkpoint agree on arrays.
        import json

        return json.loads(json.dumps(asdict(self)))


CONFIG = Protocol()


def save(path, **data):
    tmp = path.with_suffix(".tmp")
    torch.save(dict(protocol=CONFIG.metadata(), **data), tmp)
    tmp.replace(path)


def read(path):
    data = torch.load(Path(path), map_location="cpu", weights_only=True)
    if data.get("protocol") != CONFIG.metadata():
        raise ValueError(
            f"{path}: incompatible or missing protocol, expected {CONFIG.version}"
        )
    if not isinstance(data.get("step"), int) or "network" not in data:
        raise ValueError("Missing step or network")
    return data
