"""Five layers on the rotating sphere, with the original mesh floor."""

import json
from types import SimpleNamespace
import numpy as np
import torch
from . import fb
from enjade import ShellMaterial
from training.clothtransformer_online import AcceptedSample, Physics
from training.scan_clothtransformer_collision import Probe
from .fixed_sampler import RecordedClip, advance_recorded_frame
from .model import load_eval
from .protocol import CONFIG
from .validate import trial_metrics
from .yielding import pause_if_requested


def zup(x):
    return np.ascontiguousarray(
        x[..., [0, 2, 1]] * np.array([1, -1, 1], dtype=np.float32)
    )


class Sphere(RecordedClip):
    def __init__(self, assets, frames):
        with np.load(assets / "full.npz") as d:
            self.cloth = zup(d["x"])
            self.body = zup(d["body"][: 601 + frames])
            n = len(self.cloth)
            if n != 5 * 2601 or self.body.shape != (601 + frames, 2948, 3):
                raise ValueError("Unexpected rotation benchmark geometry")
            self.rest = np.concatenate([self.cloth, self.body[0]])
            self.pinned = np.arange(len(self.rest)) >= n
            self.labels = (~self.pinned).astype("i")
            self.meta = {"family": "rotation", "mesh_floor": True}
            self.materials = None
            self.fixed = []
            faces = d["f"]
            for i in range(5):
                start = i * 2601
                local = (
                    faces[(faces[:, 0] >= start) & (faces[:, 0] < start + 2601)] - start
                )
                self.fixed.append(
                    (
                        SimpleNamespace(
                            vertices=self.cloth[start : start + 2601], faces=local
                        ),
                        False,
                        i,
                    )
                )
            self.fixed.append(
                (SimpleNamespace(vertices=self.body[0], faces=d["b"]), True, 5)
            )
        with np.load(assets / "settled.npz") as seed:
            self.q, self.v = seed["q"], seed["v"]
        self.targets = self

    def __getitem__(self, frame):
        return np.concatenate([self.cloth, self.body[frame]])

    def timestep(self, frame, dt):
        if frame != 601:
            raise ValueError("Only the initial state is recorded")
        return self.q, self.v, self[frame]


def xy(x):
    xy = x.reshape(5, 2601, 3)[..., :2].astype(np.float64)
    return xy[..., 0] + 1j * xy[..., 1]


@torch.no_grad()
def rotate(weights, output, assets, frames, *, net=None):
    if not 1 <= frames <= 600:
        raise ValueError("Use 1 to 600 frames")
    from solver import metadata
    if net is None:raise ValueError("Explicit deployment network required")
    step=500000
    clip = Sphere(assets, frames)
    mat = ShellMaterial(
        thickness=0.001, young=52000.0, density=400.0, bending_modulus=0.003 * 1.1 / 50
    )
    p = Physics(
        CONFIG.hz,
        0.001,
        0.0005,
        0.0001,
        0.0005,
        52000.0,
        400.0,
        mat.bending_modulus * 12 * (1 - 0.3**2) / (52000.0 * 0.001**3),
        0.6,
        100.0,
    )
    area = fb.Area()
    with area:
        probe = Probe(
            clip,
            CONFIG.hz,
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
        sample = AcceptedSample("rotation", p, {"frame": 601}, probe)
        # The static sphere supplies a uniform shell directly to Probe.
        # WorldBatch also needs those same two material fields as node data.
        clip.materials = {i: dict(thickness=0.001, young=52000.0) for i in range(5)}
        world = fb.WorldBatch([sample], net, 1)
    def forbidden(*args,**kwargs): raise AssertionError("PCG or assembly during inference")
    assert probe.owner.linesearch is None
    probe.owner.pcg.solve=probe.owner.pcg.initialize=forbidden
    probe.owner.assembly.call_prefix=probe.owner.assembly.call_material=forbidden
    initial = xy(clip.q[: world.n])
    records = []
    angles = [np.zeros(5)]
    for frame in range(601, 601 + frames):
        pause_if_requested(torch.cuda.synchronize)
        if frame == 601:
            probe.prepare(frame)
        else:
            advance_recorded_frame(sample, frame)
            sample.check["frame"] = frame
        world.prepare([0], [0] if frame == 601 else [])
        for outer in range(1, CONFIG.eval_iterations + 1):
            ok, *_ = world.run([0], train=False)
            if not ok[0]:
                break
        row = dict(frame=frame, outer=outer, **trial_metrics(world))
        row["retries_to_date"]=int(world.retry_count[0]) if hasattr(world,"retry_count") else 0
        records.append(row)
        if not row["valid"]:
            break
        trial = world.backend.trials[0][: world.n].cpu().numpy()
        phase = np.angle((xy(trial) * initial.conj()).sum(1))
        angles.append(np.unwrap(np.stack([angles[-1], phase]), axis=0)[1])
        row["angle_deg"] = float(np.rad2deg(angles[-1]).mean())
        row["layers_deg"] = np.rad2deg(angles[-1]).tolist()
        sample.can_continue = world.commit([0])[0]
        if not sample.can_continue:
            row.update(valid=False, error="commit failed")
            break
    complete = len(records) == frames and records[-1]["valid"]
    result = dict(
        step=step,
        protocol=metadata(net),
        scene="sphere-mesh-floor",
        complete=complete,
        frames_requested=frames,
        records=records,
    )
    tmp = output.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, allow_nan=False))
    tmp.replace(output)
    print("rotation", step, records[-1])
    if not complete:
        raise RuntimeError("Rotation failed, see saved trial diagnostics")
