"""Paired native FB evaluation of online SMCG supervision."""

import argparse
import gc
import json
from pathlib import Path
import numpy as np
import torch
from enjade import ShellMaterial
from enjade.common import runtime as gpu
from training.enjade_recorded_rollout import RecordedRolloutSampler, _pcg_disabled
from training.clothtransformer_online import AcceptedSample, Physics
from training.scan_clothtransformer_collision import Probe
from training.train_enjade_corpus import CompiledNetwork, prepare_corrections
from training.smcg_head import (
    PooledHead,
    VertexHead,
    Recorder,
    decode,
    make_curvature_head,
)


def log(**kw):
    print(json.dumps(kw), flush=True)


def sample_at(sampler, family, path, frame, exact, *, pcg_inner=None):
    clip = sampler.cache(family, path)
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
    cfg = None
    if pcg_inner is not None:
        from enjade import SimulationCfg

        cfg = SimulationCfg(dt=1 / p.hz, sweeps=50)
        cfg.solver.inner = pcg_inner
        cfg.solver.linesearch = True
        cfg.solver.hybrid_dat_coordinates = "auto"
    probe = Probe(
        clip,
        p.hz,
        p.margin,
        gap=p.gap,
        fb_width=p.fb_width,
        material=material,
        stiffness=p.stiffness,
        friction=p.friction,
        check_assembly=False,
        hybrid_dat="auto",
        cold_reseed=True,
        quadratic=exact,
        solver_cfg=cfg,
    )
    if pcg_inner is None:
        probe.owner.pcg.solve = _pcg_disabled
    sample = AcceptedSample(family, p, probe(frame, check_contacts=False), probe)
    sample.recorded_history = clip.historical_seed(frame)
    return sample


def runner(sample, net, exact, head):
    return prepare_corrections(
        sample,
        net,
        None,
        None,
        native_fb=True,
        smcg_exact=exact,
        full_graph=True,
        projection_head=head,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("panel", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--vto-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("high")
    frames = list(
        dict.fromkeys(
            (r["source"], Path(r["path"]), r["frame"])
            for line in args.panel.read_text().splitlines()
            if "path" in (r := json.loads(line))
        )
    )
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    roots = list(map(Path, state["config"]["recorded_root"]))
    net = CompiledNetwork(bf16=True, scale_head=False)
    net.original.load_state_dict(state["network"])
    net.smcg_supervision = state["config"].get("smcg_supervision")
    net.original.requires_grad_(False)
    with gpu.stream(gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):
        if args.vto_only:
            frames = [f for f in frames if f[0] == "human_vto"]
        evaluate(args, frames, roots, net, state.get("curvature_head"))


@torch.no_grad()
def errors(head, rows):
    x = rows[:, :-9] if isinstance(head, PooledHead) else rows[:, :-8]
    scale = rows[:, -5:-3]
    b = rows[:, -3:-1]
    two = rows[:, -9] > 0.5

    def matrix(y):
        a, c, h = decode(y, scale)
        c = torch.where(two, c, 1e-6)
        h = torch.where(two, h, 0.0)
        ridge = 1e-4 * torch.maximum(a, c)
        return torch.stack((a + ridge, h, h, c + ridge), 1).view(-1, 2, 2)

    exact = matrix(rows[:, -8:-5])
    pred = matrix(rows[:, :3] if isinstance(head, VertexHead) else head(x))

    def solve(h):
        return torch.linalg.solve(h, b.unsqueeze(-1)).squeeze(-1)

    ref = solve(exact)
    step = solve(pred)
    return torch.stack(
        [
            (pred - exact).norm(dim=(1, 2)) / exact.norm(dim=(1, 2)),
            (step - ref).norm(dim=1) / ref.norm(dim=1).clamp_min(1e-15),
        ],
        1,
    )


def trial(net, sampler, family, path, frame, kind, head, rec):
    exact = kind != "student"
    sample = sample_at(sampler, family, path, frame, exact)
    recorder = rec if kind == "labels" else head if kind == "student" else None
    run, stage = runner(sample, net, exact, recorder)
    times = []
    for i in range(1 if kind == "labels" else 6):
        if i:
            sample.probe.prepare(frame)
        rec.reset()
        metrics = {}
        start, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        start.record()
        valid, _ = run(sample, 50, diagnostics=metrics)
        end.record()
        end.synchronize()
        if valid < 50 or not sample.can_continue:
            break
        if i:
            times.append(start.elapsed_time(end))
    row = dict(
        source=family,
        frame=frame,
        kind=kind,
        valid=valid,
        status=int(sample.owner.integration.status[0, 2].item()),
        committed=sample.can_continue,
        initial=metrics["initial_rms"][0],
        final=metrics["final_rms"][0],
        ms=float(np.median(times)) if len(times) == 5 else None,
    )
    if kind == "labels":
        return rec.valid()
    clip = sample.probe.clip
    if valid == 50 and sample.can_continue:
        q = (
            torch.from_dlpack(sample.probe.world.position_data)
            .view(-1, 3)
            .cpu()
            .numpy()
        )
        row["drift_mm"] = float(
            np.sqrt(
                np.mean(((q - clip.positions[frame + 1])[~clip.pinned] ** 2).sum(1))
            )
            * 1000
        )
    log(**row)


def evaluate(args, frames, roots, net, weights):
    sampler = RecordedRolloutSampler(roots, split="val", seed=42, quadratic=True)
    width = net.original.width if net.smcg_supervision == "pooled" else None
    head = make_curvature_head(net.smcg_supervision, net.original.width).cuda()
    if weights is not None:
        head.load_state_dict(weights)
    head.requires_grad_(False)
    head.predict = torch.compile(head.solve, fullgraph=True, dynamic=True)
    rec = Recorder(3 if isinstance(head, VertexHead) else width)
    if isinstance(head, VertexHead):
        head.project = torch.compile(head.forward, fullgraph=True, dynamic=True)
        rec.vertex_head = head
    labels = []
    for family, path, frame in sorted(frames, key=lambda x: x[0] != "human_vto"):
        for kind in (
            ("labels", "teacher", "student") if weights is not None else ("teacher",)
        ):
            rows = trial(net, sampler, family, path, frame, kind, head, rec)
            if kind == "labels":
                labels.append(rows)
            gc.collect()
    if weights is None:
        return
    dataset = torch.cat(labels)
    if not len(dataset):
        raise RuntimeError("No valid held-out labels")
    e = errors(head, dataset)
    torch.save(dataset.cpu(), args.out / "heldout.pt")
    log(
        n=len(dataset),
        median=e.median(0).values.tolist(),
        p90=e.quantile(0.9, dim=0).tolist(),
    )


if __name__ == "__main__":
    main()
