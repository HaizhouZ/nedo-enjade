"""Same 60 states, same enjade trial equations and no line search in any run."""

import sys, gc
from pathlib import Path
import torch, numpy as np
from training.nedo_fb import fb
from training.nedo_fb.validate import no_assembly, trial_metrics
from training.nedo_fb.rotate import (
    Sphere,
    ShellMaterial,
    Physics,
    Probe,
    AcceptedSample,
)
from training.nedo_fb.model import load_eval

from report import save

ref = Path("../nedo-fb-natural-schur-soc-500k/run/rotation")
source = ref / "sweep400_500/dist/500000.npz"


class ResetSphere(Sphere):
    def timestep(self, frame, dt):
        X = np.concatenate((self.traj[frame - 2], self.body[frame - 1]))
        Y = np.concatenate((self.traj[frame - 3], self.body[frame - 2]))
        return X, (X - Y) * 300, self[frame]


def load_model(tag):
    path = Path(tag)
    return load_eval(path if path.suffix == ".pt" else path / "run/weights_006000.pt")[
        0
    ]


@torch.no_grad()
def build(tag,src):
    area = fb.Area()
    net = load_model(tag).train()
    clip = ResetSphere(ref, 600)
    clip.traj = src
    D = 0.003 * 1.1 / 50
    mat = ShellMaterial(
        thickness=0.001, young=52000.0, density=400.0, bending_modulus=D
    )
    p = Physics(
        300.0,
        0.001,
        0.0005,
        0.0001,
        0.0005,
        52000.0,
        400.0,
        D * 12 * (1 - 0.3**2) / (52000.0 * 1e-9),
        0.6,
        100.0,
    )
    with area:
        probe = Probe(
            clip,
            300,
            p.margin,
            gap=p.gap,
            fb_width=p.fb_width,
            material=mat,
            stiffness=p.stiffness,
            friction=p.friction,
            check_assembly=False,
            hybrid_dat="auto",
            cold_reseed=True,
            quadratic=True,
        )
        clip.materials = {i: dict(young=52000.0, thickness=0.001) for i in range(5)}
        sample = AcceptedSample("rotation", p, {"frame": 605}, probe)
        w = fb.WorldBatch([sample], net, 1)
    assert probe.owner.linesearch is None
    return w, probe, net
