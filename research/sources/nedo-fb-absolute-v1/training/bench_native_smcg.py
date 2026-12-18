"""Paired native PCG / PCG + two-dimensional minimization on recorded cloth frames."""

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import torch
from enjade import ShellMaterial, SimulationCfg
from enjade.common import runtime as gpu
from enjade.common.fields import Field
from training.clothtransformer_online import Physics
from training.enjade_matrix import cloth_matrix_views, apply_cloth_matrix_views
from training.enjade_recorded_rollout import RecordedRolloutSampler
from training.scan_clothtransformer_collision import Probe


def project(d, s, b, residual, hs):
    # Native residual forwarding leaves r=b-Hd. Reuse it for the line search too.
    hd = b - residual
    a, c = (d * hd).sum(), (s * hs).sum()
    cross = (d * hs).sum()
    x, y = (d * b).sum(), (s * b).sum()
    det = a * c - cross.square()
    ok = (a > 0) & (c > 0) & (det > 1e-6 * a * c)
    denom = torch.where(ok, det, 1.0)
    alpha, beta = (x * c - cross * y) / denom, (a * y - cross * x) / denom
    ok = ok & torch.isfinite(alpha) & torch.isfinite(beta)
    return (
        torch.where(ok, alpha * d + beta * s, d),
        torch.where(ok, b - (alpha * hd + beta * hs), residual),
    )


compiled_project = torch.compile(project, fullgraph=True, dynamic=True)


def vec(x):
    return torch.from_dlpack(x).view(-1, 3)


def run(clip, frame, repeats, inner, use):
    p = Physics(**clip.meta["physics"])
    material = ShellMaterial(
        thickness=p.thickness,
        young=p.young,
        density=p.density,
        bending_modulus=p.young
        * p.thickness**3
        * p.bending_scale
        / (12 * (1 - 0.3**2)),
    )
    cfg = SimulationCfg(dt=1 / p.hz, sweeps=5)
    cfg.solver.inner = inner
    cfg.solver.linesearch = True
    cfg.solver.hybrid_dat_coordinates = "auto"
    probe = Probe(
        clip,
        p.hz,
        p.margin,
        gap=p.gap,
        fb_width=p.fb_width,
        stiffness=p.stiffness,
        friction=p.friction,
        material=material,
        cold_reseed=True,
        quadratic=True,
        solver_cfg=cfg,
    )
    o = probe.owner
    assert (
        o.linesearch is not None and o.pcg.residual_forwarding and o.refinement is None
    )
    a = o.assembly.data
    views = cloth_matrix_views(a)
    d, b, r, soft = map(vec, (a.displacement, a.rhs, a.residual, a.soft_result))
    trial, anchor = map(vec, (o.integration.trial, o.integration.anchor))
    free = torch.as_tensor(~clip.pinned, device="cuda")
    off = int(o.integration.integers[0, Field.collision_thickness].item())
    radius = torch.from_dlpack(o.integration.scalars)[0, off : off + len(d)]
    q, v, target = clip.timestep(frame, 1 / p.hz)
    hist = o.contact.history

    def reset():
        for arr, clean in probe.scratch:
            arr.copy_(clean)
        for arr in (hist.control, o.plane.data.active, o.plane.data.state):
            arr.zero_()
        hist.free_count.fill_(hist.free.shape[-1])
        hist.order_rank.fill_(-1)
        o.integration.status[:, 2:].zero_()
        probe.world.set_kinematics(q, v)
        probe.world.set_targets(target)

    def steps(use, audit=False):
        o.begin_frame()
        prev = None
        for i in range(5):
            o.prepare_outer(int(i == 0))
            if audit:
                check()
                rms.append(float(b[free].square().mean().sqrt()))
            if not use:
                o.solve_outer(o.final_accept if i == 4 else None)
            else:
                o._reset_predictor(False)
                o.pcg.solve()
                if i:
                    hs = apply_cloth_matrix_views(views, prev)
                    if audit:
                        hd = apply_cloth_matrix_views(views, d)
                        errors.append(
                            float((hd - (b - r)).norm() / hd.norm().clamp_min(1e-20))
                        )
                    step, updated = compiled_project(d, prev, b, r, hs)
                    d.copy_(step)
                    soft.copy_(step)
                    r.copy_(updated)
                old = trial.clone()
                o.finish_outer(o.final_accept if i == 4 else None)
                prev = trial - old
            if audit:
                check()

    def check():
        status = int(o.integration.status[0, 2].item())
        diag = a.diagnostic.numpy().reshape(-1).tolist()
        if status or any(diag):
            raise ValueError((status, diag))

    def measure():
        # Re-evaluate at the final trial before commit, outside timed replay.
        o.prepare_outer(0)
        check()
        rms.append(float(b[free].square().mean().sqrt()))
        n = int(o.integration.status[0, 1].item())
        slots = torch.from_dlpack(hist.rows)[0, :n].long()
        inp = torch.from_dlpack(o.assembly.contact_inputs)[0, slots[slots >= 0]]
        ids, w = inp[:, :4].contiguous().view(torch.int32), inp[:, 4:8]
        keep = w.abs().sum(1) > 1.5
        ids, w = ids[keep].long().clamp_min(0), w[keep]

        # Thickness shortfall at native contact witnesses, not a global CCD test.
        def shortfall(pos):
            sep = (pos[ids] * w[:, :, None]).sum(1).norm(dim=1)
            gaps = sep - (radius[ids] * w.abs()).sum(1)
            if not clip.meta["family"].startswith("human"):
                gaps = torch.cat((gaps, pos[free, 2] - radius[free]))
            return float((-gaps).clamp_min(0).max() * 1000) if gaps.numel() else 0.0

        return dict(
            rms=rms,
            hd_error=max(errors, default=0),
            witnesses=len(w),
            trial_mm=shortfall(trial),
            anchor_mm=shortfall(anchor),
            mismatch_mm=float((trial[free] - anchor[free]).norm(dim=1).max() * 1000),
        )

    rms, errors = [], []
    rec = dict(
        source=clip.meta["family"],
        frame=frame,
        inner=inner,
        smcg=use,
        dat=probe.sim.pcg_options.hybrid_dat_coordinates,
        ls=cfg.solver.linesearch_method,
    )
    try:
        reset()
        steps(use, True)
        rec.update(measure())
        reset()
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.current_stream()
        with gpu._suspend_capture_gc(), torch.cuda.graph(graph, stream=stream):
            steps(use)
            o.commit_frame()
        times = []
        start, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        for rep in range(repeats + 2):
            reset()
            start.record()
            graph.replay()
            end.record()
            end.synchronize()
            check()
            if rep >= 2:
                times.append(start.elapsed_time(end))
        pos = vec(probe.world.position_data)
        rec.update(
            ms=float(np.median(times)),
            drift_mm=float(
                (
                    pos[free]
                    - torch.as_tensor(clip.positions[frame + 1], device="cuda")[free]
                )
                .square()
                .sum(1)
                .mean()
                .sqrt()
                * 1000
            ),
        )
        del graph
    except ValueError as e:
        rec.update(error=str(e), rms=rms)
    print(json.dumps(rec), flush=True)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("panel", type=Path)
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--only", default="")
    parser.add_argument("--exclude", default="")
    args = parser.parse_args()
    frames = list(
        dict.fromkeys(
            (x["source"], Path(x["path"]), x["frame"])
            for line in args.panel.read_text().splitlines()
            if "path" in (x := json.loads(line))
        )
    )
    sampler = RecordedRolloutSampler(
        {p.parent for _, p, _ in frames}, split="val", seed=42, quadratic=True
    )
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream), gpu.stream(gpu.Stream(handle=stream.cuda_stream)):
        for family, path, frame in sorted(frames, key=lambda f: f[0] != "human_vto"):
            for inner in (100, 50, 20, 10):
                for use in (False, True):
                    name = f"{family}-{frame}-{inner}-{int(use)}"
                    if (args.only and not name.startswith(args.only)) or (
                        args.exclude and name.startswith(args.exclude)
                    ):
                        continue
                    run(sampler.cache(family, path), frame, args.repeats, inner, use)
                    gc.collect()


if __name__ == "__main__":
    main()
