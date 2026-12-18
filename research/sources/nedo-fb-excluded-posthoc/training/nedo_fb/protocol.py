"""The serialised protocol is part of the model, including non-parametric operations."""

from dataclasses import asdict, dataclass
from pathlib import Path
import torch, os


@dataclass(frozen=True)
class Protocol:
    version: str = "nedo-fb-dual-response-v3"
    objective: str = "direct-frozen-increment+post-trial-soc-fb"
    probe: str = "response"
    heads: str = "official-direction-and-log-scale"
    rejected: str = "geometry-only-frozen-quadratic-on-original-d"
    backward: str = "official-per-branch-normalize-backward"
    optimizer: str = "muon-adamw-readout-projection-around-zero-control-on-observed-logits"
    multiplier_transport: str = "minimal rotation on matched normals, frozen geometry adjoint"
    width: int = 96
    initial_scale: float = 2.5e-5
    local_k: float = 6.
    direction_peak: float = 2.4
    scale_peak: float = 6.0
    cold_temperature: float = 3.
    shared_scale_grad: float = .5
    depth: int = 1
    failure_edge_change: float = 4.0
    seed: int = 317
    hz: int = 300
    batch_size: int = 16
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
        data.update(
            history="pre gradient, applied trial delta, learned scale. Carry across continued frames, reset on cold reseed",
            node_fields=["normalized current force", "normalized previous force", "previous update over scale"],
            input_channels=9,aggregation="one hop mean",initialization="NeDO original",precision="FP32",
            activation="original bounded tanh on both heads",global_rms="peak share cap .25, RMS/4 floor",
        )
        return data


CONFIG = Protocol()


def save(path, **data):
    tmp = path.with_suffix(".tmp")
    torch.save(dict(protocol=CONFIG.metadata(), **data), tmp)
    tmp.replace(path)


def read(path, legacy=False):
    data = torch.load(Path(path), map_location="cpu", weights_only=True)
    if legacy or data.get("protocol") != CONFIG.metadata():
        raise ValueError(
            f"{path}: incompatible or missing protocol, expected {CONFIG.version}"
        )
    if not isinstance(data.get("step"), int) or "network" not in data:
        raise ValueError("Missing step or network")
    return data
