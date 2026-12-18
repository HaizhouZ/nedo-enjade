"""Check the BSR block layout and perturb just the preconditioned coupling input."""

from pathlib import Path
import gc
import json
import os
from training.nedo_fb import fb
from training.nedo_fb.yielding import pause_if_requested
from training.nedo_fb.model import load_eval
from training.nedo_fb.protocol import CONFIG
from training.enjade_matrix import apply_cloth_matrix_views as apply

torch = fb.torch


def case(sampler, family, net):
    area = sampler.area = fb.Area()
    with area:
        sample = sampler.sample_batch(family, batch_size=1, max_attempts=32)[0]
        world = fb.WorldBatch([sample], net, 1)
    world.prepare([0], [0])
    n = world.n
    prev = torch.zeros((1, len(world.backend.trials[0]), 3), device="cuda")
    prev[0, :n] = 1.0e-4 * torch.arange(
        3 * n, device="cuda", dtype=torch.float32
    ).sin().reshape(n, 3)
    (z, e, w), ok = world.local.probes(world, prev, "action")
    assert ok.item()
    b = world.force()
    views = world.local.views[world.owners[0]]
    D = views[-1][: 3 * n, 3:6].reshape(1, n, 3, 3)

    def act(x):
        full = torch.zeros_like(prev[0])
        full[:n] = x[0]
        return apply(views, full, world.local.enabled[0])[:n][None]

    def err(x, y):
        diff = (D @ x.unsqueeze(-1)).squeeze(-1) - y
        return float(diff.norm() / y.norm().clamp_min(1e-30))

    checks = [err(z, b), err(e, b - act(z)), err(w, act(prev[:, :n]))]

    # Cold start. The artificial v above is used solely to test D w = A v.
    def move(e):
        return net(
            reference=z,
            defect=e,
            action=w * 0,
            history=world.hist,
            pinned=world.mask,
            graph=world.graph,
        )[0]

    u = move(e)
    ablated = move(e * 0)

    def q(x):
        return float((x.double() * (0.5 * act(x).double() - b)).sum())

    def diff(x, y):
        return float((x - y).norm() / y.norm().clamp_min(1e-30))

    row = dict(
        family=family,
        clip=str(sample.clip),
        frame=sample.check["frame"],
        checks=checks,
        rel_change=diff(u, ablated),
        defect_over_z=float(e.norm() / z.norm()),
        q_reference=q(z),
        q_ablated=q(ablated),
        q_model=q(u),
    )
    print(row, flush=True)
    torch.cuda.synchronize()
    return row


with (
    fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)),
    torch.no_grad(),
):
    assert CONFIG.probe == "action"
    net, _ = load_eval("action/run/weights_006000.pt")
    ds = Path(os.environ["NEDO_DATASET"])
    roots = [ds / s for s in (ds / "recorded_roots.txt").read_text().splitlines()]
    sampler = fb.RecordedRolloutSampler(roots, split="val", seed=CONFIG.seed)
    rows = []
    for family in sorted(sampler.catalog):
        pause_if_requested(torch.cuda.synchronize)
        rows.append(case(sampler, family, net))
        gc.collect()
    Path("audit.json").write_text(json.dumps(rows, allow_nan=False, indent=2))
    assert max(max(r["checks"]) for r in rows) < 0.001
