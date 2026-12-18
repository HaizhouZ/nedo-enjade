"""Offline audit on the original 27 starts. Never calls the optimizer or PCG solve.
Measure trial dL/dd on allowed steps. Score only frozen Q for out-of-range
requests and never send such a request to enjade's collision search.
"""

import json, os, gc, sys
from pathlib import Path
import torch
from training.nedo_fb import fb
from training.nedo_fb.validate import metadata
from training.nedo_fb.model import load_eval
from training.nedo_fb.protocol import CONFIG
from watch import SEEDS, val
from compare import inputs

out = Path("analysis/cg")


@torch.no_grad()
def rollout(net, world, seed, family, step, fp):
    owner = world.owners[0]
    world.prepare([0], [0])
    for outer in range(1, 51):
        pre = world.force()
        if not world.valid(pre)[0]:
            raise ValueError("invalid incoming state")
        d = net(
            gradient=-pre,
            history=world.hist,
            q=world.context,
            graph=world.graph,
            root=world.root,
            pinned=world.mask,
        )
        i, j = world.edges
        gap = d.index_select(1, i) - d.index_select(1, j)
        stress = max(
            (gap.square().sum(-1) / world.change_limit).amax().sqrt().item(),
            (d.square().sum(-1).amax() / world.max_move_sq[0]).sqrt().item(),
        )
        full = d.new_zeros(1, len(world.backend.trials[0]), 3).index_copy_(
            1, world.idx, d
        )
        enabled = world.local.training_quadratic(world, full)
        q, grad, ok = world.local.frozen[owner]
        assert bool(ok) and bool(enabled[0])
        slope = -(pre * d).sum()
        q_rad = (d[0] * grad).sum()
        row = dict(
            model=CONFIG.probe,
            step=step,
            seed=seed,
            family=family,
            outer=outer,
            severity=stress,
            slope=float(slope),
            radial_Q_J=float(q_rad),
            length_ratio=float(2 * (q - slope) / (-slope)) if slope < 0 else None,
            valid=False,
        )
        if stress <= 1:
            be = world.backend
            be.load_proposal(full, enabled)
            world.local.recover(full)
            be.advance(world.stage)
            world.local.refresh(world.owners, 2)
            post = world.force()
            if world.valid(post)[0]:
                L, g, energy, normal, tangent, r = world.local.score(world, post)
                p = (d * g).sum()
                assert torch.isfinite(p)
                row.update(
                    valid=True,
                    radial_L_J=float(p),
                    radial_soc_J=float(p - q_rad),
                    energy_J=float(energy[0]),
                    soc_J=float(normal[0] + tangent[0]),
                    force_rms_N=float(r.square().sum(-1).mean().sqrt()),
                )
                world.hist.copy_(
                    net.commit(world.hist, -pre, d, enabled.bool(), world.mask)
                )
        print(json.dumps(row, allow_nan=False), file=fp, flush=True)
        if not row["valid"]:
            break


def audit(step):
    net, k = load_eval(Path(CONFIG.probe) / "run" / f"weights_{step:06d}.pt")
    assert step == k
    net.train()  # Enable training matrix views, weights remain fixed under no_grad
    d = Path(os.environ["NEDO_DATASET"])
    roots = [d / s for s in (d / "recorded_roots.txt").read_text().splitlines()]
    target = out / f"{CONFIG.probe}-{step}-radial.jsonl"
    with open(target.with_suffix(".partial"), "w") as fp:
        for seed in SEEDS:
            expected = {
                r["family"]: inputs(r)
                for r in json.loads(val("base", 50000, seed).read_text())["records"]
            }
            sampler = fb.RecordedRolloutSampler(roots, split="val", seed=seed)
            sampler.test_hz = 300
            for family in sorted(sampler.catalog):
                area = sampler.area = fb.Area()
                with area:
                    sample = sampler.sample_batch(
                        family, batch_size=1, max_attempts=32
                    )[0]
                    world = fb.WorldBatch([sample], net, 1)
                assert inputs(metadata(sample, 300)) == expected[family]
                assert not sample.check["status"] and world.owners[0].linesearch is None
                rollout(net, world, seed, family, step, fp)
                torch.cuda.synchronize()
                print(step, seed, family, flush=True)
                del world, sample, area
                sampler.area = None
                gc.collect()
    target.with_suffix(".partial").replace(target)


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(
        (3 << 30) / torch.cuda.get_device_properties(0).total_memory
    )
    with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):
        for s in sys.argv[1:]:
            audit(int(s))
