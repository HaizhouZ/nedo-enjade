"""The serialised protocol is part of the model, including non-parametric operations."""

from dataclasses import asdict, dataclass
from pathlib import Path
import os
import torch


@dataclass(frozen=True)
class Protocol:
    version: str = "nedo-fb-direct-v1"
    objective: str = "direct-frozen-increment+post-trial-soc-fb"
    probe: str = os.environ.get("NEDO_PROBE", "physical")
    force_unit_N: float = 0.1
    displacement_unit_m: float = 1.0e-4
    heads: str = "single-direct-physical-or-plain"
    backward: str = "per-sample-l2-per-head"
    optimizer: str = "torch-muon-adamw"
    width: int = 96
    depth: int = 1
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

        data = json.loads(json.dumps(asdict(self)))
        if self.probe in ("mixed", "context"):
            data.update(
                training_rates=[300, 120, 60],
                max_frame_horizon=1,
                node_metadata=["dt_ms", "mass_g", "young_MPa", "thickness_mm"]
                if self.probe == "context"
                else [],
            )
        return data


CONFIG = Protocol()
if CONFIG.probe not in {
    "physical",
    "plain",
    "plainlog",
    "vector",
    "vlog",
    "mixed",
    "context",
    "local",
    "static",
    "robust",
    "robustlocal",
}:
    raise ValueError(CONFIG.probe)


def save(path, **data):
    tmp = path.with_suffix(".tmp")
    torch.save(dict(protocol=CONFIG.metadata(), **data), tmp)
    tmp.replace(path)


def read(path, legacy=False):
    data = torch.load(Path(path), map_location="cpu", weights_only=True)
    if legacy:
        p = data["protocol"]
        if not (
            CONFIG.probe == "plain"
            and p["version"] == "nedo-fb-absolute-v1"
            and p["probe"] == "first_order"
        ):
            raise ValueError("Only the fixed-unit first_order control is supported")
    elif data.get("protocol") != CONFIG.metadata():
        raise ValueError(
            f"{path}: incompatible or missing protocol, expected {CONFIG.version}"
        )
    if not isinstance(data.get("step"), int) or "network" not in data:
        raise ValueError("Missing step or network")
    return data
