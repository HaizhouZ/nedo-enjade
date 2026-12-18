"""Generate native enjade FB/DAT trajectories as topology-grouped training archives."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random
import time

import numpy as np

from enjade import ClothCfg, ContactSettings, PlaneCfg, SceneCfg, ShellMaterial, Simulation, SimulationCfg, TriangleMeshCfg
from training.clothtransformer_online import draw_physics


def grid(n, width):
    x, y = np.meshgrid(np.linspace(-width / 2, width / 2, n, dtype=np.float32),
                       np.linspace(-width / 2, width / 2, n, dtype=np.float32))
    vertices = np.column_stack((x.ravel(), y.ravel(), np.zeros(n * n, dtype=np.float32)))
    a = np.arange(n * n, dtype=np.int32).reshape(n, n)[:-1, :-1].ravel()
    faces = np.concatenate((np.stack((a, a + 1, a + n), axis=1),
                            np.stack((a + n, a + 1, a + n + 1), axis=1)))
    return vertices, faces


def scene_for(kind, n, rng, physics):
    x, faces = grid(n, rng.uniform(0.22, 0.34))
    if kind.startswith("layered"):
        count = int(kind.removeprefix("layered") or 2)
        spacing = rng.uniform(0.001, 0.008) + physics.thickness
        layers = []
        for index in range(count):
            layer = x.copy()
            layer[:, :2] += rng.uniform(-0.015, 0.015, size=2)
            layer[:, 2] = 0.025 + spacing * index
            layers.append(layer)
        triangles = [faces] * count
        pinned = [False] * count
    else:
        obstacle, obstacle_faces = grid(13, rng.uniform(0.15, 0.26))
        radius = np.linalg.norm(obstacle[:, :2], axis=1)
        height = rng.uniform(0.005, 0.03)
        shape = rng.choice(("ridge", "dome", "ramp"))
        if shape == "ridge":
            obstacle[:, 2] = height * np.exp(-np.square(obstacle[:, 0] / 0.035))
        elif shape == "dome":
            obstacle[:, 2] = height * np.exp(-np.square(radius / 0.045))
        else:
            obstacle[:, 2] = height * np.clip(0.5 + obstacle[:, 0] / 0.15, 0, 1)
        obstacle[:, 2] += 0.030
        x[:, 2] = obstacle[:, 2].max() + rng.uniform(0.004, 0.018)
        layers = [x, obstacle]
        triangles = [faces, obstacle_faces]
        pinned = [False, True]
    contact = ContactSettings(normal_form="fb", radius=physics.gap, margin=physics.margin,
                              soft_contact_width=physics.fb_width, friction=physics.friction,
                              stiffness=physics.stiffness, capacity=16384)
    parts = {}
    material_parameters = []
    for index, (vertices, mesh_faces, fixed) in enumerate(zip(layers, triangles, pinned, strict=True)):
        scale = rng.uniform(0.75, 1.25) if index and not fixed else 1.0
        thickness = 1e-5 if fixed else physics.thickness * scale
        young = physics.young / scale
        material = ShellMaterial(thickness=thickness, density=physics.density, young=young,
                                 bending_modulus=young * thickness**3 * physics.bending_scale / (12 * (1 - 0.3**2)))
        parts[f"part_{index}"] = ClothCfg(
            geometry=TriangleMeshCfg(vertices=vertices, faces=mesh_faces),
            material=material, pin_where=(lambda x, y, z: np.ones(len(x), dtype=bool)) if fixed else None,
            prescribed_collider=fixed)
        material_parameters.append({"thickness": thickness, "young": young, "density": physics.density,
                                    "bending_modulus": material.bending_modulus})
    ids = np.repeat(np.arange(len(layers), dtype=np.int32), [len(x) for x in layers])
    offsets = np.cumsum([0, *[len(x) for x in layers]])
    faces = np.concatenate([part + offset for part, offset in zip(triangles, offsets[:-1], strict=True)])
    scene = SceneCfg(cloth=parts, planes={"ground": PlaneCfg()}, contact=contact)
    return scene, np.concatenate(layers), faces, ids, np.asarray(pinned)[ids], material_parameters


def record(kind, n, steps, rng, physics, *, graph):
    scene, rest, faces, ids, pinned, materials = scene_for(kind, n, rng, physics)
    cfg = SimulationCfg(dt=1 / physics.hz, sweeps=5)
    cfg.solver.inner = 100
    cfg.solver.linesearch = False
    cfg.solver.hybrid_dat_coordinates = None
    sim = Simulation(scene, cfg=cfg, cache_capacity=1 << 20)
    world = sim.worlds[0]
    velocity = np.zeros_like(rest)
    velocity[~pinned, :2] = rng.uniform(-0.045, 0.045, size=2)
    if kind == "layered":
        velocity[ids == 1, 2] = -rng.uniform(0.025, 0.095)
    world.set_kinematics(rest, velocity)
    world.set_targets(rest)
    if graph:
        sim.enable_graph()
    positions, velocities, contact = [rest], [velocity], [0]
    stopped = None
    for _ in range(steps):
        try:
            sim.step()
        except (RuntimeError, FloatingPointError) as error:
            if not sim.failed:
                raise
            stopped = str(error)
            break
        positions.append(world.positions())
        velocities.append(world.velocity.numpy())
        pairs = world.contact_snapshot(forces_only=True)["ids"]
        labels = ids[pairs.clip(min=0)]
        low = np.where(pairs >= 0, labels, 2).min(axis=1)
        high = np.where(pairs >= 0, labels, -1).max(axis=1)
        contact.append(int((high > low).sum()))
    contact = np.asarray(contact, dtype=np.int32)
    usable = np.flatnonzero((contact > 0) & (np.arange(len(contact)) < len(contact) - 1))
    return dict(rest=rest, triangles=faces, part_ids=ids, pinned=pinned, positions=np.stack(positions),
                velocities=np.stack(velocities), contact_count=contact, usable_frames=usable,
                native_status=np.zeros(len(contact), dtype=np.int32)), {
                    "source": kind, "physics": asdict(physics), "materials": materials,
                    "dt": 1 / physics.hz, "frames": len(positions), "usable_frames": len(usable),
                    "stop_reason": stopped,
                }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-family", type=int, default=24)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--resolution", type=int, default=33)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--graph", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if args.per_family <= 0 or args.steps < 3 or args.resolution < 3:
        parser.error("Require positive counts and at least three steps and vertices per side")
    args.output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    # Share the exact configured physical distributions with online training.
    physics_rng = random.Random(args.seed)
    with (args.output / "generation.jsonl").open("x", buffering=1) as report:
        for kind in ("obstacle", "layered"):
            accepted = 0
            for attempt in range(args.per_family * 12):
                started = time.perf_counter()
                physics = draw_physics(physics_rng)
                data, meta = record(kind, args.resolution, args.steps, rng, physics, graph=args.graph)
                meta.update(attempt=attempt, seed=args.seed, elapsed_s=time.perf_counter() - started)
                if len(data["usable_frames"]) >= 3:
                    file = f"{kind}-{accepted:05d}.npz"
                    np.savez_compressed(args.output / file, **data, metadata=json.dumps(meta))
                    meta["file"] = file
                    accepted += 1
                print(json.dumps(meta), file=report)
                print(kind, accepted, meta["frames"], meta["usable_frames"], meta["stop_reason"], flush=True)
                if accepted == args.per_family:
                    break
            else:
                raise RuntimeError(f"Only generated {accepted} usable {kind} trajectories")


if __name__ == "__main__":
    main()
