"""Train NeDO on resident enjade 20x10 state/force histories, without simulation."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from nedo.nn.network import LearnedOptimizer
from nedo.state import History
from training.batched_muon import BatchedMuon
from training.smcg_step import smcg_step
from training.triton_graph import SymmetricTritonGraph


class Bucket:
    def __init__(self, batch, faces, pinned, device, batch_size):
        self.data = tuple(torch.from_numpy(np.concatenate(col)).to(device) for col in zip(*batch, strict=True))
        n = self.data[0].shape[2]
        self.pinned = torch.as_tensor(pinned, dtype=torch.bool, device=device)
        edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
        loops = np.repeat(np.arange(n)[:, None], 2, axis=1)
        edges = np.unique(np.concatenate((edges, edges[:, ::-1], loops)), axis=0)
        stacked = (edges[None] + np.arange(batch_size)[:, None, None] * n).reshape(-1, 2)
        self.graph = SymmetricTritonGraph.build(torch.as_tensor(stacked.T, device=device), n * batch_size)
        self.count = len(self.data[0])
        self.batch_size = batch_size

    def sample(self, rng):
        index = torch.randint(self.count, (self.batch_size,), device=self.pinned.device, generator=rng)
        outer = torch.randint(1, 5, (self.batch_size,), device=self.pinned.device, generator=rng)
        q, g, end, context = (value[index] for value in self.data)
        batch = torch.arange(self.batch_size, device=self.pinned.device)
        previous = outer - 1
        q0 = q[batch, outer]
        step = q0 - q[batch, previous]
        goal = torch.where((outer == 4)[:, None, None], end, q[batch, (outer + 1).clamp(max=4)]) - q0
        return g[batch, outer], g[batch, previous], step, goal, context, self.pinned, self.graph


def archives(roots, cap):
    """Group by real topology and keep the source split shared by related clips."""
    groups, layouts = defaultdict(list), {}
    family_counts = defaultdict(int)
    bad = 0
    rejected_boundary = 0
    for root in roots:
        with (root / "manifest.jsonl").open() as report:
            for raw in map(json.loads, report):
                if "file" not in raw:
                    continue
                name = raw["file"]
                family = raw.get("family", f"pressed_{raw.get('layers')}_layers")
                split = raw.get("split", raw.get("source_split", "train"))
                if raw.get("source_clip"):
                    value = hashlib.sha256(raw["source_clip"].encode()).digest()[0]
                    split = "val" if value % 8 == 0 else "train"
                with np.load(root / name, allow_pickle=False) as data:
                    contact = (data["sandwich_frames"] if "sandwich_frames" in data else
                               np.flatnonzero(data["contact_count"] > 0))
                    contact = contact[contact > 0]
                    if not len(contact):
                        continue
                    take = contact[np.linspace(0, len(contact) - 1, min(cap, len(contact)), dtype=int)]
                    metadata = json.loads(data["metadata"].item())
                    physics = metadata["physics"]
                    q_all = data["rhs_positions"]
                    g_all = data["rhs_history"]
                    assert q_all.shape == g_all.shape and q_all.shape[1] == 5
                    n = q_all.shape[2]
                    q, g = q_all[take - 1].astype(np.float32), -g_all[take - 1].astype(np.float32)
                    end = data["positions"][take, :n].astype(np.float32)
                    pinned = data["pinned"] if "pinned" in data else np.zeros(n, dtype=bool)
                    pinned = pinned[:n]
                    consistent_boundary = np.ones(len(take), dtype=bool)
                    if "targets" in data and pinned.any():
                        targets = data["targets"][take - 1, :n][:, pinned]
                        mismatch = np.abs(end[:, pinned] - targets).max(axis=(1, 2))
                        consistent_boundary = mismatch <= 2e-5
                        rejected_boundary += int((~consistent_boundary).sum())
                    part = data["part_ids"][:n]
                    faces = data["triangles"].astype(np.int64)
                    faces = faces[(faces < n).all(axis=1)]
                    # Point conditioning separates global contact parameters and per-layer material.
                    materials = metadata.get("materials")
                    thickness, young, density = (np.full(n, physics[k], dtype=np.float32)
                                                 for k in ("thickness", "young", "density"))
                    if materials:
                        for i, material in enumerate(materials):
                            mask = part == i
                            thickness[mask], young[mask], density[mask] = (
                                material[k] for k in ("thickness", "young", "density"))
                    context = np.column_stack((
                        np.full(n, math.log2(120 * metadata["dt"]) / 2),
                        np.full(n, physics["gap"] / 0.001),
                        np.full(n, physics["fb_width"] / 0.001),
                        np.log2(thickness / 0.001),
                        np.log2(young / 1e5),
                        np.log2(density / 1e3),
                        np.full(n, physics["friction"]),
                        np.full(n, math.log2(physics["stiffness"] / 1e3)),
                        np.full(n, math.log2(1 + metadata.get("plate_mass_kg", 0))),
                    )).astype(np.float32)
                    valid = (np.isfinite(q).all(axis=(1, 2, 3)) & np.isfinite(g).all(axis=(1, 2, 3))
                             & np.isfinite(end).all(axis=(1, 2)))
                    if not valid.all():
                        bad += int((~valid).sum())
                    valid &= consistent_boundary
                    if not valid.any():
                        continue
                    fingerprint = hashlib.sha256(faces.tobytes() + pinned.tobytes()).hexdigest()
                    key = split, family, n, fingerprint
                    layouts[key] = faces, pinned
                    count = int(valid.sum())
                    groups[key].append((q[valid], g[valid], end[valid],
                                        np.broadcast_to(context[None], (count, n, len(context[0]))).copy()))
                    family_counts[split, family] += count
    return groups, layouts, dict((f"{s}/{f}", n) for (s, f), n in family_counts.items()), bad, rejected_boundary


def objective(model, g, old, prev_step, target, context, pinned, graph):
    mask = pinned[None, :, None]
    g = g.masked_fill(mask, 0)
    old = old.masked_fill(mask, 0)
    prev_step = prev_step.masked_fill(mask, 0)
    target = target.masked_fill(mask, 0)
    # The archives contain forces but no Hessian diagonal. Estimate a bounded
    # positive diagonal from the past secant only, with an isotropic fallback.
    secant = g - old
    scale = (secant.square().sum(dim=(1, 2), keepdim=True).sqrt() /
             prev_step.square().sum(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-9)).clamp(1, 1e9)
    slope = secant * prev_step / prev_step.square().clamp_min(1e-14)
    diag = torch.where((slope > 0) & (prev_step.abs() > 1e-7), slope, scale)
    diag = torch.minimum(torch.maximum(diag, scale * 0.1), scale * 10)
    direction, _ = model(gradient=g, history=History(old, prev_step, None), pinned=pinned,
                         graph=graph, node_context=context, local_curvature=diag)
    direction = direction.masked_fill(mask, 0)
    proposal = smcg_step(direction, g, old, prev_step, diag)
    target_flat = target.flatten(1)
    direction_flat = direction.flatten(1)
    proposal_flat = proposal.flatten(1)
    norm = torch.linalg.vector_norm(target_flat, dim=1)
    valid = (norm > 1e-7).float()
    angular = torch.nn.functional.cosine_similarity(direction_flat, target_flat, dim=1, eps=1e-8)
    projected = torch.nn.functional.cosine_similarity(proposal_flat, target_flat, dim=1, eps=1e-8)
    relative = (torch.linalg.vector_norm(proposal_flat - target_flat, dim=1) / norm.clamp_min(1e-7))
    count = valid.sum().clamp_min(1)
    loss = ((1 - angular + 0.25 * (1 - projected) + 0.05 * torch.log1p(relative)) * valid).sum() / count
    return loss, torch.stack((
        (angular * valid).sum() / count, (projected * valid).sum() / count,
        (relative.clamp(max=1e6) * valid).sum() / count, valid.mean(),
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=500_000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--frames-per-clip", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=250)
    parser.add_argument("--validate-every", type=int, default=5000)
    parser.add_argument("--checkpoint-every", type=int, default=5000)
    parser.add_argument("--wandb-project")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.updates, args.batch_size, args.frames_per_clip, args.log_every,
           args.validate_every, args.checkpoint_every) <= 0:
        parser.error("Counts must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "checkpoint.pt"
    metrics_path = args.output / "metrics.jsonl"
    if not args.resume and (checkpoint.exists() or metrics_path.exists()):
        parser.error("Existing run. Use --resume or a new output path.")
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    torch._dynamo.config.recompile_limit = 96
    device = "cuda"
    start = time.perf_counter()
    groups, layouts, coverage, bad, rejected_boundary = archives(args.data, args.frames_per_clip)
    banks = dict(train=defaultdict(list), val=defaultdict(list))
    for key, records in groups.items():
        split, family, _, _ = key
        banks[split][family].append(Bucket(records, *layouts[key], device, args.batch_size))
    del groups
    if not banks["train"] or not banks["val"]:
        raise ValueError("Need both training and held-out samples")
    torch.cuda.synchronize()
    startup = dict(preload_seconds=time.perf_counter()-start, coverage=coverage, invalid_frames=bad,
                   rejected_boundary_frames=rejected_boundary, gpu_dataset_bytes=torch.cuda.memory_allocated())
    (args.output / "data-summary.json").write_text(json.dumps(startup, indent=2) + "\n")
    print(json.dumps(startup), flush=True)
    net_cfg = dict(width=96, depth=1, context_channels=9, direction_only=True)
    net = LearnedOptimizer(**net_cfg).cuda()
    model = torch.compile(objective, dynamic=True, fullgraph=True, options={"triton.cudagraphs": False})
    optimizers = (
        BatchedMuon([p for p in net.parameters() if p.ndim == 2], lr=1e-4),
        torch.optim.AdamW([p for p in net.parameters() if p.ndim != 2], lr=1e-4, fused=True),
    )
    rng = torch.Generator(device=device).manual_seed(args.seed)
    choice = np.random.default_rng(args.seed)
    config = dict(data=[str(p.absolute()) for p in args.data], batch_size=args.batch_size,
                  frames_per_clip=args.frames_per_clip, seed=args.seed, network=net_cfg,
                  objective="offline_enjade_teacher_direction_smcg_secant")
    first, run_id = 0, None
    if args.resume:
        state = torch.load(checkpoint, weights_only=False, map_location="cpu")
        if config != state["config"]:
            raise ValueError("Resume requires matching data and model configuration")
        net.load_state_dict(state["network"])
        for opt, value in zip(optimizers, state["optimizers"], strict=True):
            opt.load_state_dict(value)
        rng.set_state(state["gpu_rng"])
        choice.bit_generator.state = state["choice_rng"]
        first, run_id = state["step"], state["wandb_id"]
    run = None
    if args.wandb_project:
        import wandb
        run = wandb.init(project=args.wandb_project, config=config, id=run_id,
                         resume="must" if run_id else None)

    def save(step):
        if not all(torch.isfinite(p).all().item() for p in net.parameters()):
            raise RuntimeError(f"Nonfinite parameters at {step}")
        tmp = checkpoint.with_suffix(".tmp")
        torch.save(dict(step=step, config=config, network=net.state_dict(),
                        optimizers=[o.state_dict() for o in optimizers], gpu_rng=rng.get_state(),
                        choice_rng=choice.bit_generator.state, wandb_id=None if run is None else run.id), tmp)
        tmp.replace(checkpoint)

    def validate():
        result = {}
        vrng = torch.Generator(device=device).manual_seed(args.seed + 100)
        with torch.no_grad():
            for family, buckets in banks["val"].items():
                values = [model(net, *bucket.sample(vrng))[0] for bucket in buckets[:4]]
                result[f"val/{family}/loss"] = torch.stack(values).mean().item()
        return result

    try:
        families = tuple(banks["train"])
        last_log = first
        started = time.perf_counter()
        loader_host = 0.0
        metrics_total = torch.zeros(5, device=device)
        with metrics_path.open("a", buffering=1) as log:
            for step in range(first + 1, args.updates + 1):
                before = time.perf_counter()
                family = families[choice.integers(len(families))]
                buckets = banks["train"][family]
                batch = buckets[choice.integers(len(buckets))].sample(rng)
                loader_host += time.perf_counter() - before
                for opt in optimizers:
                    opt.zero_grad(set_to_none=True)
                loss, values = model(net, *batch)
                loss.backward()
                for opt in optimizers:
                    opt.step()
                metrics_total += torch.cat((loss.detach()[None], values.detach()))
                due = step % args.log_every == 0 or step == args.updates or step == first + 1
                if due:
                    values = (metrics_total / (step - last_log)).tolist()
                    elapsed = time.perf_counter() - started
                    payload = dict(zip(("train/loss", "train/direction_cosine", "train/smcg_cosine",
                                        "train/relative_update_error", "train/valid_fraction"), values, strict=True))
                    payload.update({"step": step, "progress/percent": 100 * step / args.updates,
                                    "train/updates_per_s": (step - last_log) / elapsed,
                                    "timing/loader_host_ms_per_update": loader_host * 1e3 / (step - last_log)})
                    if step % args.validate_every == 0 or step == args.updates:
                        payload.update(validate())
                    print(json.dumps(payload), file=log, flush=True)
                    print(json.dumps(payload), flush=True)
                    if run:
                        run.log({k: v for k, v in payload.items() if k != "step"}, step=step)
                    metrics_total.zero_()
                    last_log, started, loader_host = step, time.perf_counter(), 0.0
                if step % args.checkpoint_every == 0 or step == args.updates or step == first + 1:
                    save(step)
    finally:
        if run:
            run.finish()


if __name__ == "__main__":
    main()
