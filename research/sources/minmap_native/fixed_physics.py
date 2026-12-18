"""Bounded online curriculum over scene families and motion phases."""

import math
import random
from copy import copy
from dataclasses import replace


def motion(meta):
    return meta.get("motion") or meta.get("rotation") or meta["family"]


class Curriculum:
    def __init__(self, sources, seed):
        self.sources = list(sources)
        self.rng = random.Random(seed)
        self.scores = {}
        self.queue = []
        self.planned = {}
        self.seen = set()

    def state(self):
        return dict(
            scores=self.scores,
            queue=self.queue,
            planned=self.planned,
            seen=self.seen,
            rng=self.rng.getstate(),
        )

    def restore(self, state):
        self.rng.setstate(state["rng"])
        self.scores, self.queue = state["scores"], state["queue"]
        self.planned, self.seen = state["planned"], state["seen"]

    def group(self, index):
        # Reserve one slot per family each cycle. Draw the other slots
        # from live scores, with a 5:1 maximum priority ratio.
        if index not in self.planned:
            if not self.queue:
                self.queue = self.sources.copy()
                self.rng.shuffle(self.queue)
                for i in range(len(self.sources) // 2):
                    self.queue.insert(2 * i + 1, None)
            source = self.queue.pop()
            if source is None:
                source = self.rng.choices(
                    self.sources, [self.weight(s) for s in self.sources]
                )[0]
            self.planned[index] = source
        return self.planned[index]

    def block(self, frame, reuse):
        # Dense human meshes take much longer per correction. Limit consecutive
        # updates on a single body motion while keeping every family in rotation.
        start = index = 0
        while True:
            source = self.group(index)
            count = min(reuse, 24) if source.startswith("human") else reuse
            if frame < start + count:
                return source, start, start + count, index
            start += count
            index += 1

    def weight(self, key):
        return 1 + 4 * self.scores.get(key, 0.5)

    def frame(self, clip, rng):
        n = len(clip.frames)
        prefix = (clip.meta["family"], motion(clip.meta))
        bins = min(8, n)
        # Also start shortly before difficult intervals.
        w = [self.weight((*prefix, i)) for i in range(bins)]
        i = rng.choices(
            range(bins), [0.8 * a + 0.2 * b for a, b in zip(w, w[1:] + w[-1:])]
        )[0]
        return int(clip.frames[rng.randrange(i * n // bins, (i + 1) * n // bins)])

    def update(self, source, samples, stats):
        import numpy as np

        costs = []
        for s, start, end, ok in zip(
            samples,
            stats["initial_rms"],
            stats["final_rms"],
            stats["committed"],
            strict=True,
        ):
            clip = s.probe.clip
            n = len(clip.frames)
            idx = int(np.searchsorted(clip.frames, s.check["frame"]))
            phase = ((idx + 1) * min(8, n) - 1) // n
            key = (source, motion(clip.meta), phase)
            cost = 1.0
            if ok and end is not None and math.isfinite(end) and math.isfinite(start):
                cost = end / (max(start, 1e-6) + end)
            self.scores[key] = 0.9 * self.scores.get(key, 0.5) + 0.1 * cost
            self.seen.add(key[:2])
            costs.append(cost)
        self.scores[source] = 0.95 * self.scores.get(source, 0.5) + 0.05 * sum(
            costs
        ) / len(costs)
        physics = {
            "physics/" + k: sum(getattr(s.physics, k) for s in samples) / len(samples)
            for k in vars(samples[0].physics)
        }
        from training.cloth_randomization import coverage
        if all(hasattr(s.probe.clip, "sampled_friction") for s in samples):
            physics["physics/warmstart_penalty"] = physics.pop("physics/stiffness")
            physics.update(coverage(samples))
        return {
            **physics,
            "sampling/difficulty": self.scores[source],
            "sampling/motions_seen": len(self.seen),
            "sampling/families_seen": len({k[0] for k in self.seen}),
            "physics/randomized_fraction": sum(
                hasattr(s.probe.clip, "velocity_rate") for s in samples
            )
            / len(samples),
        }


def perturb(clip, p, rng, stratum=None):
    """Copy only metadata. Recorded geometry and the host prefetch cache stay immutable."""

    def factor(lo, hi):
        return math.exp(rng.uniform(math.log(lo), math.log(hi)))

    from training.cloth_randomization import contact_draw
    out = copy(clip)
    ih, ig, iy, count = stratum or (0, 0, 0, 1)
    u = (ih + rng.random()) / count
    if count > 1:
        hz = 30.0 if ih == 0 else 480.0 if ih == count-1 else 30 * 16**u
    else:
        hz = 30.0 if u < .05 else 480.0 if u < .10 else factor(30,480)
    hz = 300.0  # Keep the original RNG sequence for all non-dt draws.
    gap = .0002 + .0008 * (ig + rng.random()) / count
    out.velocity_rate = hz / p.hz
    out.materials = {}
    first = None
    for _, fixed, part in clip.fixed:
        mat = dict(clip.materials[part]) if clip.materials else {}
        if fixed:
            out.materials[part] = mat or dict(thickness=1e-5)
            continue
        # The archive has already established separation, so only thin each layer.
        thick = mat.get('thickness',p.thickness) * rng.uniform(.5,1.)
        density = mat.get('density',p.density) * factor(.7,1.4)
        u = (iy+rng.random()) / count if first is None else rng.random()
        young = 8000 * 125**u
        poisson = mat.get('poisson',.3)
        plate = 12*(1-poisson**2)
        old = mat.get('bending_modulus')
        base = p.bending_scale if old is None else old*plate/(mat['young']*mat['thickness']**3)
        bend = base*factor(.4,2.5)
        mat.update(thickness=thick, young=young, density=density,
                   bending_modulus=young*thick**3*bend/plate,
                   membrane_damping_time=factor(1e-6,5e-4), bending_damping_time=factor(1e-6,1e-3))
        out.materials[part] = mat
        if first is None:
            first=replace(p,hz=hz,gap=gap,margin=gap,thickness=thick,young=young,
                          density=density,bending_scale=bend)
    return out, contact_draw(out, first, rng)
