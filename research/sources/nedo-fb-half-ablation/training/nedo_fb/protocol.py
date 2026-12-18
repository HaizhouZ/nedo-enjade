"""The serialised protocol is part of the model, including non-parametric operations."""

from dataclasses import asdict, dataclass
from pathlib import Path
import torch, os


@dataclass(frozen=True)
class Protocol:
    version: str = "nedo-fb-linear-stability-v1"
    objective: str = "direct-frozen-increment+post-trial-soc-fb"
    probe: str = "linear"
    arm: str = "control"
    heads: str = "unsaturated-linear-v1"
    rejected: str = "geometry-only-frozen-quadratic-on-original-d"
    backward: str = "official-per-branch-normalize-backward"
    optimizer: str = "muon-adamw"
    multiplier_transport: str = "minimal rotation on matched normals, frozen geometry adjoint"
    width: int = 96
    initial_scale: float = 1e-4
    clip_norm: float = 0.
    head_rms: bool = False
    retention: float = 1.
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
            history="pre gradient, proposal delta, learned scale. Carry across continued frames, reset on cold reseed",
            node_fields=["normalized current force", "normalized previous force", "previous update over scale"],
            input_channels=9,aggregation="one hop mean",initialization="NeDO original",precision="FP32",
            activation="linear heads, no soft clip",global_rms="current free-component RMS shared with previous gradient",
        )
        if self.arm in ("penalty","joint","half","both"):
            data.update(direction_reg_rms=.2,delta_reg_l2=1.25,normalization=self.backward)
        if self.arm in REGULARIZATION:
            direction,scale=REGULARIZATION[self.arm]
            data.update(direction_reg_rms=.2 if direction else None,
                        delta_reg_l2=1.25 if scale else None,
                        normalization="per-branch-normalize-backward")
        if self.arm in ("native","delta","edit"):
            data.update(activation="tanh on direction, 2*tanh(z/2)-1 on log increment",min_log_scale=-20.)
            if self.arm in ("delta","edit"):
                data.update(scale_memory=dict(keys=8,values=32,source="GDN2 eq9",force="log1p(free RMS in N)",norm="RMSNorm before SiLU gate",state="detached on accepted outer, reset on reseed"))
        if self.arm=="edit":
            data.update(activation="tanh direction, linear absolute log-scale target",write="softplus rate, positive weighted least squares",retention="1/(1+softplus(rate))")
        return data


REGULARIZATION = {"A":(False,True), "B":(True,False), "C":(False,False)}

ARMS = {
    "A": dict(retention=.5, backward="per-branch-normalize-then-scale-l2"),
    "B": dict(retention=.5, backward="per-branch-normalize-then-direction-l2"),
    "C": dict(retention=.5, backward="per-branch-normalize-backward"),
    "control": {},
    "edit": dict(heads="tanh+memory+log-target",probe="edit"),
    "native": dict(heads="original-tanh",probe="native"),
    "delta": dict(heads="original-tanh+scale-memory",probe="delta"),
    "decay": dict(weight_decay=.01),
    "clip": dict(clip_norm=1.0),
    "norm": dict(head_rms=True),
    "forget": dict(retention=.95),
    "half": dict(retention=.5,backward="per-branch-normalize-then-output-l2"),
    "both": dict(retention=.5,backward="joint-normalize-then-output-l2"),
    "penalty": dict(backward="per-branch-normalize-then-output-l2"),
    "joint": dict(backward="joint-normalize-then-output-l2"),
    "combined": dict(weight_decay=.01,clip_norm=1.0,head_rms=True,retention=.95),
}
def config(arm):
    return Protocol(arm=arm,**ARMS[arm])
CONFIG=config(os.environ.get("NEDO_ARM","control"))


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
