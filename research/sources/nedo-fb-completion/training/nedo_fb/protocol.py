"""The serialised protocol is part of the model, including non-parametric operations."""

from dataclasses import asdict, dataclass
from pathlib import Path
import os
import torch


@dataclass(frozen=True)
class Protocol:
    version: str = "nedo-fb-completion-v1"
    objective: str = "direct-frozen-increment+post-trial-soc-fb"
    probe: str = os.environ.get("NEDO_PROBE", "recovered")
    heads: str = "six-cholesky-entries"
    backward: str = "per-sample-full-parameter-unit-norm"
    optimizer: str = "torch-muon-adamw"
    width: int = 96
    depth: int = 1
    failure_edge_change: float = 4.0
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
        data.update(
            taps=4,
            history="accepted-within-frame",
            node_metadata=["dt_ms", "mass_g", "young_MPa", "thickness_mm"],
            node_units="mass/dt², Eh, active contact proxy (N/m)",
            hidden_row_norm=1.0,
        )
        if self.probe in ("shared", "shared_vector"):
            data.update(
                operator="local-length-times-vector",
                heads="single-vector",
                reference="shared-local-maximum",
                history="within-frame-pre-gradient-and-d",
            )
            return data
        data.update(
            operator="one-pair-inverse-bfgs",
            damping=0.5,
            history="within-frame-y-and-trial-s",
            zero_readout_init=True,
            rel_curvature_cutoff=1.0e-4,
            min_rayleigh=0.2,
            scaling="guard",
        )
        return data


CONFIG = Protocol()
if CONFIG.probe not in {"fixed", "recovered", "prior", "shared", "shared_vector"}:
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
