"""Check the trained policy and its inputs at actual SOC-FB outer states.
Only unmodified actions are sent to the physical solver, all checks are side-effect free."""

import gc, os, sys
from pathlib import Path
import torch, numpy as np
from training.nedo_fb import fb
from training.nedo_fb.validate import metadata, no_assembly
from training.nedo_fb.model import load_eval
from training.nedo_fb.action import local_units
from report import seeds, meta, load, save
from extra import Reference


@torch.no_grad()
def run(folder):
    net, _ = load_eval(Path(folder) / "run/weights_006000.pt")
    old = (
        Reference("../nedo-fb-natural-schur-soc-500k/run/weights_500000.pt")
        .cuda()
        .eval()
    )
    baseline = load("../nedo-fb-gain-ablation/base/validation", 6000)
    root = Path(os.environ["NEDO_DATASET"])
    paths = [root / r for r in (root / "recorded_roots.txt").read_text().splitlines()]
    rows = []
    for seed in seeds:
        sampler = fb.RecordedRolloutSampler(paths, split="val", seed=seed)
        sampler.test_hz = 300
        for family in sorted(sampler.catalog):
            arena = sampler.area = fb.Area()
            with arena:
                s = sampler.sample_batch(family, batch_size=1, max_attempts=32)[0]
                w = fb.WorldBatch([s], net, 1)
            assert meta(metadata(s, 300)) == meta(baseline[seed, family][1])
            owner = w.owners[0]
            owner.pcg.initialize = owner.assembly.call_prefix = (
                owner.assembly.call_material
            ) = no_assembly
            w.prepare([0], [0])
            for i in range(1, 16):
                if i in (1, 2, 3, 5, 15):
                    rows.append(check(w, net, old, i, seed, family))
                ok, *_ = w.run([0], train=False)
                if not ok[0]:
                    break
            torch.cuda.synchronize()
            del w, s, arena, owner
            sampler.area = None
            gc.collect()
    save(Path(folder) / "observed.csv", rows)
    for tag in [
        "energy",
        "coordinate",
        "amplitude",
        "zero_history_rel",
        "flip_rel",
        "old_amplitude_factor",
        "rotated_rel",
    ]:
        vals = [r[tag] for r in rows if r[tag] != None]
        print(tag, len(vals), np.percentile(vals, [0, 50, 100]))


def check(w, net, old, i, seed, family):
    g = -w.force()
    k = local_units(w.context, torch.stack(w.contact_stiffness))
    h = w.hist
    kw = dict(graph=w.graph, root=w.root, pinned=w.mask)

    def d(force=g, H=h, K=k):
        return net(gradient=force, history=H, q=K, **kw)

    def old_first(force):
        return old(gradient=force, history=old.initial_history(force), **kw)

    a = d()

    def err(y):
        return float((y - a).norm() / a.norm())

    def transform(m, l):
        # E'(x') = m E(x'/l). K carries units energy/length^2.
        factors = g.new_tensor([m / l] * 3 + [l] * 3).repeat(net.taps)
        return err(d(g * (m / l), h * factors, k * (m / l / l)) / l)

    def rot(x):
        return torch.stack([x[..., 1], -x[..., 0], x[..., 2]], -1)

    y = d(rot(g), rot(h.unflatten(-1, (-1, 3))).flatten(-2))
    return dict(
        seed=seed,
        family=family,
        outer=i,
        energy=max(transform(c, 1.0) for c in (1.0e-3, 1.0e3)),
        coordinate=max(transform(1.0, c) for c in (1.0e-3, 1.0e3)),
        amplitude=max(err(d(g * c, h * c) / c) for c in (0.1, 2.0, 10.0)),
        zero_history_rel=err(d(H=h * 0)) if i > 1 else None,
        flip_rel=err(-d(-g, -h)),
        old_amplitude_factor=float(old_first(2 * g).norm() / old_first(g).norm())
        if i == 1
        else None,
        rotated_rel=float((y - rot(a)).norm() / a.norm()),
    )


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(
        (3 << 30) / torch.cuda.get_device_properties(0).total_memory
    )
    with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):
        run(sys.argv[1])
