"""Use the same nine starts. Inspect the real SMCG proposal VJP before normalization."""

import gc, json, os
from pathlib import Path
from training.nedo_fb import fb
from training.nedo_fb.yielding import pause_if_requested
from training.nedo_fb.model import load_eval
from training.nedo_fb.protocol import CONFIG
from training.nedo_fb.subspace import project, pullback

torch = fb.torch


def case(sampler, family, net):
    area = sampler.area = fb.Area()
    with area:
        sample = sampler.sample_batch(family, batch_size=1, max_attempts=32)[0]
        world = fb.WorldBatch([sample], net, 1)
    world.prepare([0], [0])
    out = []
    for k in (1, 2):
        b = world.force().clone()
        world.run([0], train=False)
        r = dict(
            family=family,
            clip=str(sample.clip),
            frame=sample.check["frame"],
            outer=k,
            valid=bool(world.result[0]),
        )
        out.append(r)
        if not r["valid"]:
            break
        score, g, q, normal, tangent, force = world.local.score(world, world.force())
        u, v, au, av = world.local.cache[:4]
        d, q0, _, a, c, cache = project(u, v, au, av, b)
        for val, ref in [
            (d, world.hist.last_update),
            (q0.flatten(), q),
            (a.flatten(), world.alpha),
        ]:
            torch.testing.assert_close(val, ref)
        du, qu, _, a2, _, _ = project(2 * u, v, 2 * au, av, b)
        pg = pullback(cache, g, 0.0)
        tg = pullback(cache, g, CONFIG.penalty)

        def rel(x, y):
            return float((x - y).norm() / y.norm().clamp_min(1e-25))

        def radial(v):
            return float((u.double() * v.double()).sum())

        def alignment(w, z):
            return float(
                (w.double() * z.double()).sum().abs()
                / (w.double().norm() * z.double().norm()).clamp_min(1.0e-30)
            )

        r.update(
            step_change=rel(du, d),
            q_diff=float(qu - q0),
            a=float(a),
            a2=float(a2),
            physical_J=float(score),
            soc_J=float(normal + tangent),
            raw_grad_J=radial(pg),
            total_grad_J=radial(tg),
            cos_physical=alignment(u, pg),
            cos_total=alignment(u, tg),
            pred_grad_J=float(-2 * CONFIG.penalty * a * (a - 1)),
            direct_quad_grad_J=radial(au - b),
        )
        if k == 2 and cache[-1].item() > 0:
            # Check invariance to an additive copy of the last step in double precision.
            uu, vv, aa, ab, bb = (x.double() for x in (u, v, au, av, b))
            base = project(uu, vv, aa, ab, bb)
            shifted = project(uu + vv, vv, aa + ab, ab, bb)
            if shifted[-1][-1].item() > 0:
                r.update(
                    add_previous_step_change=rel(shifted[0], base[0]),
                    alpha_gap=float((shifted[3] - base[3]).abs()),
                    cos_prev=alignment(tg, v),
                )
    torch.cuda.synchronize()
    return out


with (
    fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)),
    torch.no_grad(),
):
    assert CONFIG.probe == "absolute" and os.environ.get("SMCG_EVAL_DIRECT") != "1"
    net, _ = load_eval("absolute/run/weights_006000.pt")
    ds = Path(os.environ["NEDO_DATASET"])
    roots = [ds / s for s in (ds / "recorded_roots.txt").read_text().splitlines()]
    sampler = fb.RecordedRolloutSampler(roots, split="val", seed=CONFIG.seed)
    rows = []
    for family in sorted(sampler.catalog):
        pause_if_requested(torch.cuda.synchronize)
        rows.extend(case(sampler, family, net))
        gc.collect()
    reference = json.loads(Path("absolute/run/val_006000.json").read_text())["records"]

    def key(r):
        return r["family"], r["clip"], r["frame"], r["outer"]

    assert list(map(key, rows)) == [key(r) for r in reference if r["outer"] <= 2]
    Path("absolute/scale_audit.json").write_text(
        json.dumps(rows, allow_nan=False, indent=2)
    )
    for key in [
        "step_change",
        "q_diff",
        "cos_physical",
        "cos_total",
        "raw_grad_J",
        "total_grad_J",
        "direct_quad_grad_J",
        "add_previous_step_change",
        "alpha_gap",
        "cos_prev",
    ]:
        vals = [abs(r[key]) for r in rows if key in r]
        print(key, len(vals), fb.np.median(vals), max(vals))
