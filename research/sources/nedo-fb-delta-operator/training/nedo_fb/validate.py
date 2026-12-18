"""Trial-only paired validation on fresh native worlds. No assembled matrix at inference."""

import json, os, hashlib, gc
from pathlib import Path
from . import fb
from .model import load_eval
from .protocol import CONFIG
from .yielding import pause_if_requested

torch = fb.torch


@torch.no_grad()
def trial_metrics(world):
    op = world.local.contacts[world.owners[0]]
    r = -op.rhs[: world.n]
    valid = bool(world.result[0].item()) and bool(torch.isfinite(r).all())
    if not valid:
        return dict(
            valid=False,
            status=int(world.status[0]),
            diagnostic=world.diag[0].tolist(),
            geometry_failure=bool(world.geometry_failed),
        )
    op.apply(op.g, op.eq_seed, 3)
    stats = torch.stack(
        (
            r.square().sum(-1).mean().sqrt(),
            r.sum(0).norm(),
            r.norm(dim=-1).amax(),
            op.metric.sum(),
            world.moved[0],
            world.slope[0],
        )
    )
    if not torch.isfinite(stats).all():
        return dict(valid=False, status="nonfinite")
    return dict(
        valid=True,
        **dict(
            zip(
                ("force_rms_N", "net_N", "max_vertex_N", "soc_J", "step_m", "slope_J"),
                stats.tolist(),
            )
        ),
    )


def metadata(sample, hz):
    clip = sample.probe.clip
    frame = sample.check["frame"]
    x, v, target = clip.timestep(frame, 1.0 / hz)
    hh = hashlib.sha256()
    for a in (x, v, clip.pinned, clip.rest):
        hh.update(a.tobytes())
    hh.update(
        repr(
            (
                clip.materials,
                clip.fb_scale,
                clip.friction_pairs,
                sample.physics.gap,
                sample.physics.fb_width,
            )
        ).encode()
    )
    return dict(
        frame=int(frame),
        clip=str(sample.clip),
        fingerprint=hh.hexdigest(),
        target_sha=hashlib.sha256(target.tobytes()).hexdigest(),
        hz=hz,
        young=sample.physics.young,
    )


def no_assembly(*args, **kwargs):
    raise AssertionError("matrix assembly or PCG entered the inference path")


@torch.no_grad()
def evaluate(
    weights,
    path,
    hz=300,
    legacy=False,
    seed=317,
    init=False,
    strain=False,
    ablation="",
    cutmsg=False,
    reference=None,
):
    iterations = int(os.getenv("CHECK_OUTERS", str(CONFIG.eval_iterations)))
    if reference is not None:
        net, step=reference
    elif init:
        from .model import build_model

        torch.manual_seed(CONFIG.seed)
        net, step = build_model("cuda").eval(), 0
    else:
        net, step = load_eval(weights, legacy=legacy)
    data = Path(os.environ["NEDO_DATASET"])
    sampler = fb.RecordedRolloutSampler(
        [data / s for s in (data / "recorded_roots.txt").read_text().splitlines()],
        split="val",
        seed=seed,
    )
    sampler.test_hz = hz
    net.cutmsg = cutmsg
    net.strain = strain
    net.ablation = ablation
    assert not net.training
    trace = path.with_suffix(".jsonl")
    trace.parent.mkdir(parents=True, exist_ok=True)
    records = (
        [json.loads(s) for s in trace.read_text().splitlines()]
        if trace.is_file()
        else []
    )
    done = {r["family"] for r in records if not r["valid"] or r["outer"] == iterations}

    def emit(row):
        records.append(row)
        with trace.open("a") as f:
            print(json.dumps(row, allow_nan=False), file=f)

    for family in sorted(sampler.catalog):
        pause_if_requested(torch.cuda.synchronize)
        area = sampler.area = fb.Area()
        with area:
            sample = sampler.sample_batch(family, batch_size=1, max_attempts=32)[0]
            world = fb.WorldBatch([sample], net, 1)
        meta = metadata(sample, hz)
        owner = world.owners[0]
        assert abs(float(world.local.contacts[owner].free.dt) * hz - 1) < 1.0e-5
        assert not world.local.views and owner.linesearch is None
        owner.pcg.initialize = no_assembly
        owner.assembly.call_prefix = no_assembly
        owner.assembly.call_material = no_assembly
        if family not in done:
            if sample.check["status"]:
                emit(
                    dict(
                        meta,
                        family=family,
                        outer=0,
                        valid=False,
                        status=sample.check["status"],
                    )
                )
            else:
                world.prepare([0], [0])
                pre = world.force()
                meta.update(
                    initial_rhs_N=float(pre.norm(dim=-1).square().mean().sqrt())
                )
                for outer in range(1, iterations + 1):
                    pause_if_requested(torch.cuda.synchronize)
                    if (
                        CONFIG.probe == "base"
                        and step == 50000
                        and outer in (1, 2, 3, 5, 15)
                    ):
                        cache = Path(weights).parent.parent / "observations" / str(seed)
                        cache.mkdir(exist_ok=True, parents=True)
                        torch.save(
                            dict(
                                gradient=-world.force().cpu(),
                                history=world.hist.cpu(),
                                q=world.context.cpu(),
                                edges=world.edges.cpu(),
                                root=world.root.cpu(),
                                limit=world.limit.cpu(),
                                meta=meta,
                            ),
                            cache / f"{family}-{outer:02d}.tmp",
                        )
                        (cache / f"{family}-{outer:02d}.tmp").replace(
                            cache / f"{family}-{outer:02d}.pt"
                        )
                    row = dict(meta, family=family, outer=outer)
                    try:
                        world.run([0], train=False)
                        row.update(trial_metrics(world))
                    except torch.AcceleratorError as error:
                        if "illegal memory access" not in str(error):
                            raise
                        emit(dict(row, valid=False, status="CUDA 700"))
                        raise
                    if getattr(net, "restart_on_geometry", False):
                        row["restart"] = bool(world.retried[0])
                    emit(row)
                    if not row["valid"]:
                        break
        torch.cuda.synchronize()
        del world, sample, owner, area
        sampler.area = None
        gc.collect()
    complete = [r for r in records if r["outer"] == iterations and r["valid"]]
    out = dict(
        step=step,
        iterations=iterations,
        strain=strain,
        cutmsg=cutmsg,
        ablation=ablation,
        seed=seed,
        hz=hz,
        model="legacy" if legacy else CONFIG.probe,
        complete=len(complete),
        records=records,
    )
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, allow_nan=False))
    tmp.replace(path)
    print(
        "validated",
        out["model"],
        hz,
        len(complete),
        fb.np.median([r["force_rms_N"] for r in complete]) if complete else None,
        flush=True,
    )
