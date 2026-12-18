"""Fixed starts drawn from the held-out manifest. Record every trial correction."""

from .yielding import pause_if_requested
import gc
import json
import os
from pathlib import Path
from . import fb
from .protocol import CONFIG
from .model import load_eval

from training.clothtransformer_online import SampleExhausted


@fb.torch.no_grad()
def trial_metrics(world):
    """Shared trial-only metrics for one scene after a correction."""
    q, grad, increment, a, b, r = world.local.score(world, world.force())
    values = fb.torch.stack(
        [
            q[0],
            increment[0],
            a[0] + b[0],
            r[0].square().sum(-1).mean().sqrt(),
            r[0].sum(0).norm(),
            r[0].norm(dim=-1).amax(),
        ]
    )
    finite = fb.torch.isfinite
    if (
        not world.result[0].item()
        or not finite(values).all().item()
        or not finite(grad).all().item()
    ):
        return dict(
            valid=False,
            status=int(world.status[0].item()),
            assembly_diagnostic=world.diag[0].tolist(),
            input_gradient_finite=bool(finite(world.hist.last_gradient).all().item()),
            displacement_finite=bool(finite(world.hist.last_update).all().item()),
            force_finite=bool(finite(r).all().item()),
            merit_finite=bool(finite(q).all().item()),
            gradient_finite=bool(finite(grad).all().item()),
        )
    return dict(
        valid=True,
        alpha=float(world.alpha[0]),
        beta=float(world.beta[0]),
        proposal_rms_m=float(world.proposal_rms[0]),
        correction_rms_m=float(world.correction_rms[0]),
        moved_rms_m=float(world.moved_rms[0]),
        **dict(
            zip(
                (
                    "merit",
                    "natural_increment_J",
                    "soc_J",
                    "force_rms_N",
                    "net_N",
                    "max_vertex_N",
                ),
                values.tolist(),
                strict=True,
            )
        ),
    )


@fb.torch.no_grad()
def evaluate(weights, path):
    torch = fb.torch
    dataset = Path(os.environ["NEDO_DATASET"])
    roots = [
        dataset / s for s in (dataset / "recorded_roots.txt").read_text().splitlines()
    ]
    net, step = load_eval(weights)
    sampler = fb.RecordedRolloutSampler(roots, split="val", seed=CONFIG.seed)
    records = []
    for family in sorted(sampler.catalog):
        pause_if_requested(torch.cuda.synchronize)
        area = sampler.area = fb.Area()
        with area:
            try:
                sample = sampler.sample_batch(family, batch_size=1, max_attempts=32)[0]
            except SampleExhausted as exc:
                records.append(dict(family=family, unavailable=str(exc)))
                continue
            world = fb.WorldBatch([sample], net, 1)
        world.prepare([0], [0])
        probe = sample.probe
        for outer in range(1, CONFIG.eval_iterations + 1):
            pause_if_requested(torch.cuda.synchronize)
            world.run([0], train=False)
            row = dict(
                family=family,
                frame=sample.check["frame"],
                clip=str(sample.clip),
                outer=outer,
                **trial_metrics(world),
            )
            records.append(row)
            if not row["valid"]:
                break
        torch.cuda.synchronize()
        del world, sample, probe
        gc.collect()
    complete = [
        r
        for r in records
        if r.get("outer") == CONFIG.eval_iterations and r.get("valid")
    ]
    result = dict(
        step=step,
        direct=os.getenv("SMCG_EVAL_DIRECT") == "1",
        protocol=CONFIG.metadata(),
        families=len(sampler.catalog),
        complete=len(complete),
        median_force_rms_N=float(fb.np.median([r["force_rms_N"] for r in complete]))
        if complete
        else None,
        records=records,
    )
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, allow_nan=False))
    tmp.replace(path)
    print(
        "validation",
        result["step"],
        result["complete"],
        result["median_force_rms_N"],
        flush=True,
    )
