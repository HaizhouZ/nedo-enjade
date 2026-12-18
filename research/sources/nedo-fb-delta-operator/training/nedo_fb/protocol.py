"""The serialised protocol is part of the model, including non-parametric operations."""

from dataclasses import asdict, dataclass
from pathlib import Path
import torch, os


@dataclass(frozen=True)
class Protocol:
    version: str = "nedo-fb-node-delta-v1"
    objective: str = "direct-frozen-increment+post-trial-soc-fb"
    probe: str = "node_delta"
    arm: str = "node_delta"
    heads: str = "per-vertex-delta-3x6"
    rejected: str = "geometry-only-frozen-quadratic-on-original-d"
    backward: str = "normalized-per-instance-displacement-cotangent"
    optimizer: str = "muon-adamw"
    multiplier_transport: str = "minimal rotation on matched normals, frozen geometry adjoint"
    width: int = 96
    value_unit_m_per_N: float = 1e-4
    key_eps: float = 1e-6
    clip_norm: float = 0.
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
        import json
        data=json.loads(json.dumps(asdict(self)))
        data.update(input_channels=9,history="prior residual, applied displacement and 3x6 operator per vertex. Detached. Commit on acceptance, cold reset only.",
                    aggregation="one-hop mean on features and raw residual",
                    query="physical Schur RHS and neighbor mean in N",
                    state="3x6 per free vertex, m/N",
                    controller="unit key 6, linear value 3, sigmoid beta 1",
                    node_fields=["RHS / free RMS","previous RHS / current free RMS","last update / own free RMS"],
                    initialization="zero value, random key, beta 0.5",
                    precision="FP32", output_regularization=False)
        return data

CONFIG=Protocol()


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
