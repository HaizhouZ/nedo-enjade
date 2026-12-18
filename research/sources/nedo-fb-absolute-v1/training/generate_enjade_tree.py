"""Generate short enjade 20x10 branches and aligned native force histories."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import random

import numpy as np

from enjade import Simulation, SimulationCfg
from enjade.common import runtime as gpu
from training.clothtransformer_online import draw_physics
from training.generate_enjade_corpus import scene_for


def condition(base, depth, rng):
    low, high = ((0.0002, 0.0004), (0.0004, 0.0007), (0.0007, 0.001))[depth]
    gap = rng.uniform(low, high)
    fraction = ((0.55, 0.95), (0.25, 0.60), (0.06, 0.28))[depth]
    return replace(base, gap=gap, fb_width=gap * rng.uniform(*fraction), margin=gap,
                   stiffness=base.stiffness * (0.8, 1.0, 1.25)[depth])


def native_histories(jobs, *, target_contact_frames=None):
    cfgs = []
    capture_outer = (0, 4, 9, 14, 19)
    caller = gpu.current_stream()
    for scene, q, v, targets, dt, count, part_ids in jobs:
        cfg = SimulationCfg(dt=dt, sweeps=20)
        cfg.solver.inner = 10
        cfg.solver.linesearch = False
        sim = Simulation(scene, cfg=cfg, cache_capacity=1 << 21)
        world, owner = sim.worlds[0], sim._solvers[0]
        world.set_kinematics(q, v)
        world.set_targets(targets[0] if targets.ndim == 3 else targets)
        target_sequence = gpu.tensor(targets, dtype=gpu.float32) if targets.ndim == 3 else None
        stream = gpu.Stream()
        stream.wait_stream(caller)
        parts = int(part_ids.max()) + 1
        cfgs.append(dict(sim=sim, world=world, owner=owner, stream=stream, count=count, targets=target_sequence,
                         part_ids=part_ids, parts=parts, positions=[q], velocities=[v],
                         contact_count=[0], pairs=[np.zeros((parts, parts), dtype=np.int32)],
                         rhs_positions=[], rhs_history=[], terminal=0, qualifying=0))

    for step in range(max(j["count"] for j in cfgs)):
        snapshots = []
        with gpu.concurrent_worlds():
            for j in cfgs:
                if (j["terminal"] or step >= j["count"] or
                        (target_contact_frames is not None and j["qualifying"] >= target_contact_frames)):
                    continue
                owner, stream = j["owner"], j["stream"]
                with gpu.stream(stream):
                    if j["targets"] is not None:
                        j["world"].target.copy_(j["targets"][step])
                    owner.integration.status[:, 2:].zero_()
                    owner.begin_frame()
                    q_eval, force = [], []
                    for outer in range(20):
                        owner.prepare_outer(int(outer == 0))
                        if outer in capture_outer:
                            q_eval.append(owner.integration.aligned.clone())
                            force.append(owner.assembly.data.rhs.clone())
                        accept = owner.final_accept if outer == 19 else None
                        owner.solve_outer(accept)
                    owner.commit_frame()
                caller.wait_stream(stream)
                snapshots.append((j, q_eval, force))
        if not snapshots:
            break
        for j, q_eval, force in snapshots:
            owner, world = j["owner"], j["world"]
            status = int(owner.integration.status[0, 2].item())
            if status or owner.assembly.data.diagnostic.numpy().any():
                j["terminal"] = status or 16
                continue
            q, v = world.positions(), world.velocity.numpy()
            eval_q = np.stack([buf.numpy()[:, 0, :3] for buf in q_eval])
            rhs = np.stack([buf.numpy().reshape(-1, 3) for buf in force])
            if not all(np.isfinite(array).all() for array in (q, v, eval_q, rhs)):
                j["terminal"] = 2
                continue
            pairs = world.contact_snapshot(forces_only=True)["ids"]
            labels = j["part_ids"][pairs.clip(min=0)]
            low = np.where(pairs >= 0, labels, j["parts"]).min(axis=1)
            high = np.where(pairs >= 0, labels, -1).max(axis=1)
            cross = high > low
            matrix = np.zeros((j["parts"], j["parts"]), dtype=np.int32)
            np.add.at(matrix, (low[cross], high[cross]), 1)
            engaged_parts = (matrix.sum(axis=0) + matrix.sum(axis=1)) > 0
            j["qualifying"] += int(engaged_parts.all())
            for key, value in (("positions", q), ("velocities", v), ("rhs_positions", eval_q),
                               ("rhs_history", rhs), ("contact_count", int(cross.sum())), ("pairs", matrix)):
                j[key].append(value)
    for j in cfgs:
        arrays = {key: np.asarray(j[key]) for key in
                  ("positions", "velocities", "contact_count", "rhs_positions", "rhs_history")}
        arrays["part_contact_count"] = np.stack(j["pairs"])
        arrays["native_status"] = np.zeros(len(j["positions"]), dtype=np.int32)
        arrays["rhs_outer_iteration"] = np.array(capture_outer, dtype=np.int32)
        yield arrays, j["terminal"], j["sim"].pcg_options.hybrid_dat_coordinates


def parent_frames(data, fanout, rng):
    matrix = data["part_contact_count"]
    all_parts = ((matrix.sum(axis=1) + matrix.sum(axis=2)) > 0).all(axis=1)
    candidates = np.flatnonzero(all_parts)
    if not len(candidates):
        candidates = np.flatnonzero(data["contact_count"] > 0)
    for stratum in np.array_split(candidates, min(fanout, len(candidates))):
        yield int(rng.choice(stratum))


def generate(args):
    rng = np.random.default_rng(args.seed)
    physics_rng = random.Random(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    totals = {"accepted": 0, "frames": 0, "leaves": 0}
    with (args.output / "manifest.jsonl").open("x", buffering=1) as log:
        for family in args.families:
            resolution = args.resolution or {"obstacle": 33, "layered": 23, "layered3": 19, "layered4": 19}[family]
            pending = []
            for root in range(args.roots):
                base = draw_physics(physics_rng)
                first = condition(base, 0, rng)
                scene, rest, faces, part_ids, pinned, materials = scene_for(family, resolution, rng, first)
                q = rest.copy()
                if family == "obstacle":
                    q[~pinned, 2] -= (q[~pinned, 2].min() - q[pinned, 2].max()) - 0.002
                else:
                    q[:, 2] = 0.025 + part_ids * (max(m["thickness"] for m in materials) + 0.0018)
                v = np.zeros_like(rest)
                v[~pinned, 2] = -rng.uniform(0.025, 0.065) * (part_ids[~pinned] + 1)
                pending.append((root, "r", base, first, scene, rest, faces, part_ids,
                                pinned, materials, q, v, None, None))
            for depth in range(3):
                children = []
                for offset in range(0, len(pending), args.parallel):
                    chunk = pending[offset:offset + args.parallel]
                    jobs = [
                        (replace(scene, contact=replace(scene.contact, radius=physics.gap,
                                 margin=physics.margin, soft_contact_width=physics.fb_width,
                                 stiffness=physics.stiffness)),
                         q, v, rest, 1 / physics.hz,
                         args.root_steps if depth == 0 else args.branch_steps, part_ids)
                        for (_, _, _, physics, scene, rest, _, part_ids, _, _, q, v, _, _) in chunk
                    ]
                    for task, (data, status, hybrid) in zip(chunk, native_histories(jobs, target_contact_frames=args.contact_frames), strict=True):
                        root, tag, base, physics, scene, rest, faces, part_ids, pinned, materials, _, _, parent, parent_frame = task
                        contact_frames = np.flatnonzero(data["contact_count"] > 0)
                        pairs = data["part_contact_count"]
                        all_parts = ((pairs.sum(axis=1) + pairs.sum(axis=2)) > 0).all(axis=1)
                        span = 0
                        longest = 0
                        for active in all_parts:
                            span = span + 1 if active else 0
                            longest = max(longest, span)
                        meta = dict(family=family, root=root, depth=depth, parent=parent,
                                    parent_frame=parent_frame, split="val" if root % 8 == 0 else "train",
                                    dt=1 / physics.hz, physics=asdict(physics), materials=materials,
                                    outer=20, pcg_inner=10, hybrid_dat=hybrid, frames=len(data["positions"]),
                                    contact_frames=len(contact_frames), all_part_contact_frames=int(all_parts.sum()),
                                    longest_all_part_contact_run=longest,
                                    target_contact_frames=args.contact_frames, terminal_status=status)
                        if len(contact_frames) and len(data["rhs_history"]):
                            name = f"{family}-{root:04d}-{tag}.npz"
                            np.savez_compressed(args.output / name, rest=rest, triangles=faces,
                                                pinned=pinned, part_ids=part_ids, **data,
                                                metadata=json.dumps(meta))
                            meta["file"] = name
                            totals["accepted"] += 1
                            totals["frames"] += len(contact_frames)
                            totals["leaves"] += depth == 2
                            if depth < 2:
                                for child, frame in enumerate(parent_frames(data, args.fanout, rng)):
                                    children.append((root, f"{tag}{child}", base, condition(base, depth + 1, rng),
                                                     scene, rest, faces, part_ids, pinned, materials,
                                                     data["positions"][frame], data["velocities"][frame], name, frame))
                        print(json.dumps(meta), file=log)
                print(f"{family} depth={depth} proposed={len(pending)} {totals}", flush=True)
                pending = children
    (args.output / "summary.json").write_text(json.dumps(totals, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--roots", type=int, default=20, help="Root initial states per family")
    parser.add_argument("--resolution", type=int)
    parser.add_argument("--root-steps", type=int, default=48)
    parser.add_argument("--branch-steps", type=int, default=32)
    parser.add_argument("--contact-frames", type=int, default=16)
    parser.add_argument("--fanout", type=int, default=2)
    parser.add_argument("--parallel", type=int, default=8)
    parser.add_argument("--families", nargs="+", choices=("obstacle", "layered", "layered3", "layered4"),
                        default=("obstacle", "layered", "layered3", "layered4"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.roots, args.resolution or 33, args.root_steps, args.branch_steps, args.fanout, args.parallel, args.contact_frames) <= 0:
        parser.error("Counts must be positive")
    generate(args)


if __name__ == "__main__":
    main()
