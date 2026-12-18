"""Bounded online curriculum over scene families and motion phases."""

from .protocol import CONFIG
import math
from copy import copy
from dataclasses import replace


def perturb(clip, p, rng, stratum=None):
    """Copy only metadata. Recorded geometry and the host prefetch cache stay immutable."""

    def factor(lo, hi):
        return math.exp(rng.uniform(math.log(lo), math.log(hi)))

    from training.cloth_randomization import contact_draw

    out = copy(clip)
    _, ig, iy, count = stratum or (0, 0, 0, 1)
    # Consume the legacy time-step draws to preserve the other physical samples.
    if rng.random() >= 0.10 and count == 1:
        rng.random()
    hz = float(CONFIG.hz)
    gap = 0.0002 + 0.0008 * (ig + rng.random()) / count
    out.velocity_rate = hz / p.hz
    out.materials = {}
    first = None
    for _, fixed, part in clip.fixed:
        mat = dict(clip.materials[part]) if clip.materials else {}
        if fixed:
            out.materials[part] = mat or dict(thickness=1e-5)
            continue
        # The archive has already established separation, so only thin each layer.
        thick = mat.get("thickness", p.thickness) * rng.uniform(0.5, 1.0)
        density = mat.get("density", p.density) * factor(0.7, 1.4)
        u = (iy + rng.random()) / count if first is None else rng.random()
        young = 8000 * 125**u
        poisson = mat.get("poisson", 0.3)
        plate = 12 * (1 - poisson**2)
        old = mat.get("bending_modulus")
        base = (
            p.bending_scale
            if old is None
            else old * plate / (mat["young"] * mat["thickness"] ** 3)
        )
        bend = base * factor(0.4, 2.5)
        mat.update(
            thickness=thick,
            young=young,
            density=density,
            bending_modulus=young * thick**3 * bend / plate,
            membrane_damping_time=factor(1e-6, 5e-4),
            bending_damping_time=factor(1e-6, 1e-3),
        )
        out.materials[part] = mat
        if first is None:
            first = replace(
                p,
                hz=hz,
                gap=gap,
                margin=gap,
                thickness=thick,
                young=young,
                density=density,
                bending_scale=bend,
            )
    return out, contact_draw(out, first, rng)
