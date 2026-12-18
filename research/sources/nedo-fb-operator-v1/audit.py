"""Audit the inputs to a trained network and test its cold-start scale response."""

import gc
import json
import os
from pathlib import Path
from training.nedo_fb import fb
from training.nedo_fb.yielding import pause_if_requested
from training.nedo_fb.model import load_eval, build_model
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
    row = dict(family=family, clip=str(sample.clip), frame=sample.check["frame"])
    checks = []
    prev_g = torch.zeros_like(world.hist.last_gradient)
    prev_v = torch.zeros_like(world.hist.last_update)
    for k in range(2):
        inputs = {}

        def inspect(module, args, kwargs):
            inputs.update(kwargs)

        hook = net.register_forward_pre_hook(inspect, with_kwargs=True)
        pre = world.force().clone()
        world.run([0], train=False)
        hook.remove()
        accepted = bool(world.result[0].item())
        g = inputs["gradient"]
        z = inputs["local"]
        hist = inputs["history"]
        torch.testing.assert_close(g, -pre, atol=0, rtol=0)
        torch.testing.assert_close(hist.last_gradient, prev_g, atol=0, rtol=0)
        torch.testing.assert_close(hist.last_update, prev_v, atol=0, rtol=0)
        views = world.local.views[world.owners[0]]
        D = views[-1][: 3 * n, 3:6].reshape(1, n, 3, 3)
        full = torch.zeros_like(world.backend.trials[0]).reshape(-1, 3)
        full[:n] = prev_v[0]
        av = apply(views, full, world.local.enabled[0])[:n][None]

        def err(x, y):
            return float((x - y).norm() / y.norm().clamp_min(1e-25))

        checks.append(
            [err((D @ z.unsqueeze(-1)).squeeze(-1), g), err(inputs["action"], av)]
        )

        def mat(x):
            full = torch.zeros_like(world.backend.trials[0]).reshape(-1, 3)
            full[:n] = x[0]
            return apply(views, full, world.local.enabled[0])[:n][None]

        remaining = mat(z) - g
        checks[-1].append(
            err((D @ inputs["defect"].unsqueeze(-1)).squeeze(-1), remaining)
        )
        prev_g = g.clone()
        prev_v = world.hist.last_update.clone()
        if k == 0:
            assert not hist.last_update.count_nonzero()

            def predict(r, h):
                return net(
                    **dict(
                        inputs,
                        gradient=g * r,
                        local=z * (r / h),
                        defect=inputs["defect"] * (r / h),
                    )
                )[0]

            stages = {}

            def capture(module, args, out):
                stages["before"] = args[0].clone()
                stages["after"] = out.clone()

            watch = net.output_norm.register_forward_hook(capture)
            u = predict(1.0, 1.0)
            base = stages.copy()

            def score(t):
                q1 = float((t.double() * g.double()).sum())
                q2 = float((t.double() * mat(t).double()).sum())
                assert q2 > 0
                return dict(raw=q1 + q2 / 2, scaled=-0.5 * q1 * q1 / q2, alpha=-q1 / q2)

            row["first"] = {
                "init": score(initial(**inputs)[0]),
                "learned": score(u),
                "block": score(-z),
            }
            row["rms_m"] = float(u.square().mean().sqrt())
            for name, r, h in [
                ("force2", 2.0, 1.0),
                ("matrix2", 1.0, 2.0),
                ("both2", 2.0, 2.0),
            ]:
                y = predict(r, h)
                row[name] = dict(
                    ratio=float(y.norm() / u.norm()),
                    vector_error=err(y, u * (r / h)),
                    change=err(y, u),
                    before_ln=err(stages["before"], base["before"]),
                    after_ln=err(stages["after"], base["after"]),
                )
            watch.remove()
        else:
            assert hist.last_update.count_nonzero()
            u = net(**inputs)[0]
            for name in ("action", "local", "defect"):
                row["without_" + name] = err(
                    net(**dict(inputs, **{name: 0 * inputs[name]}))[0], u
                )
        if not accepted:
            row["failed_after_input"] = k + 1
            break
    row["checks"] = checks
    torch.cuda.synchronize()
    return row


with (
    fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)),
    torch.no_grad(),
):
    mode = CONFIG.probe
    net, step = load_eval(f"{mode}/run/weights_006000.pt")
    torch.manual_seed(CONFIG.seed)
    initial = build_model("cuda").eval()
    ds = Path(os.environ["NEDO_DATASET"])
    roots = [ds / s for s in (ds / "recorded_roots.txt").read_text().splitlines()]
    sampler = fb.RecordedRolloutSampler(roots, split="val", seed=CONFIG.seed)
    rows = []
    for family in sorted(sampler.catalog):
        pause_if_requested(torch.cuda.synchronize)
        rows.append(case(sampler, family, net))
        gc.collect()
    Path(mode, "audit.json").write_text(json.dumps(rows, allow_nan=False, indent=2))
    print(mode, "checks", fb.np.max([x for r in rows for x in r["checks"]], axis=0))
    for key in ("force2", "matrix2", "both2"):
        print(
            key,
            fb.np.median(
                [[r[key]["ratio"], r[key]["vector_error"]] for r in rows], axis=0
            ),
        )
