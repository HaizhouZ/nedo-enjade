"""The serialised protocol is part of the model, including non-parametric operations."""

from dataclasses import asdict, dataclass
from pathlib import Path
import torch, os


@dataclass(frozen=True)
class Protocol:
    version: str = "nedo-fb-neural-v2"
    objective: str = "direct-frozen-increment+post-trial-soc-fb"
    probe: str = os.environ["NEURAL_ARM"]
    heads: str = "single-vector-in-local-length-units"
    rejected: str = "geometry-only-frozen-quadratic-on-original-d"
    backward: str = os.environ.get("NEURAL_REDUCTION","unit")
    optimizer: str = "torch-muon-adamw"
    width: int = 384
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
        assert self.backward in ("unit","raw")
        assert self.probe in ("physics", "generic")
        data.update(
            taps=1,
            history="last accepted trial delta and pre gradient in current timestep",
            node_fields=["mass/dt²", "Eh", "active contact proxy"]
            if self.probe == "physics"
            else [],
            node_units_N_per_m=[100.0, 1000.0, 1e6] if self.probe == "physics" else [],
            force_unit_N=100.0,
            length_unit_m=1e-4,
            channels=296,
            activation="SiLU",
            aggregation="one hop edge mean",
            initialization="zero readout, zero extra columns",
            precision="BF16 hidden, FP32 physical state and parameter gradients",
            coordinate_group="O(3)",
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
