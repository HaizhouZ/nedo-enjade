"""Press previously generated floor cloth with a free, gravity-loaded rigid plate."""

import argparse
import json
from pathlib import Path

import numpy as np

from enjade import ClothCfg, ContactSettings, PlaneCfg, SceneCfg, ShellMaterial, Simulation, SimulationCfg, TriangleMeshCfg
from enjade.model.body_model import BodyModel
from enjade.model.joints import JointModel
from enjade.solver.runtime import SolverSettings


def plate(center, size, mass):
    x, y, z = np.asarray(size) / 2
    xyz = np.array([[i, j, k] for i in (-x, x) for j in (-y, y) for k in (-z, z)], dtype=np.float32)
    tri = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                    [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]], dtype=np.int32)
    inertia = np.diag(np.array((y*y + z*z, x*x + z*z, x*x + y*y)) * (mass / 3))
    return BodyModel(xyz, tri, mass, inertia, translation=center, name="press_plate")


def start(path, rng, mass):
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(z["metadata"].item())
        q, v, rest, faces, parts = [z[key] for key in ("positions", "velocities", "rest", "triangles", "part_ids")]
    n = len(rest)
    physics = meta["physics"]
    lowest = q[:, parts == 0, 2].min(axis=1)
    base_thickness = meta["materials"][0]["thickness"]
    eligible = np.flatnonzero(lowest <= base_thickness / 2 + physics["gap"] + 0.00012)
    if not len(eligible):
        return
    # Start from a recorded low-speed floor frame; preserve its cloth positions and velocity.
    speeds = np.linalg.norm(v[eligible], axis=-1).mean(axis=1)
    frame = int(eligible[speeds.argmin()])
    layers = {}
    for i, material in enumerate(meta["materials"]):
        indices = np.flatnonzero(parts == i)
        triangles = faces[(parts[faces] == i).all(axis=1)] - indices[0]
        layers[f"layer_{i}"] = ClothCfg(
            geometry=TriangleMeshCfg(vertices=rest[indices], faces=triangles),
            material=ShellMaterial(**material))
    contact = ContactSettings(normal_form="fb", radius=physics["gap"], margin=physics["gap"],
                              soft_contact_width=physics["fb_width"], friction=physics["friction"],
                              stiffness=physics["stiffness"], capacity=65536)
    cloth_xy = q[frame, :, :2]
    center = np.median(cloth_xy, axis=0)
    width = min(float(np.ptp(cloth_xy, axis=0).min()) * 0.6, 0.18)
    thickness = 0.015
    under = (np.abs(cloth_xy - center) < width / 2).all(axis=1)
    if not under.any():
        return
    bottom = float(q[frame, under, 2].max() + rng.uniform(0.0018, 0.003))
    body = plate((*center, bottom + thickness / 2), (width, width, thickness), mass)
    guide = BodyModel([], [], 1, np.eye(3), mode="static", translation=body.translation, name="guide")
    joint = JointModel(0, 1, "prismatic", name="vertical_guide")
    model = SceneCfg(cloth=layers, planes={"floor": PlaneCfg()}, contact=contact).to_model()
    model = model.with_bodies([guide, body], joints=[joint])
    return model, q[frame], v[frame], rest, faces, parts, frame, meta, n, width


def run(path, rng, frames, mass, hz):
    sample = start(path, rng, mass)
    if sample is None:
        return None, {"source": path.name, "reason": "no eligible floor frame"}
    model, q, v, rest, faces, parts, frame, source_meta, n, width = sample
    # Auto selects local DAT for moving bodies. Use the native rigid Hybrid DAT protocol.
    settings = SolverSettings(
        inner=10, linesearch=False, hybrid_dat_coordinates="unit", affine_bodies=True,
        joint_dat=True, point_dat=True)
    cfg = SimulationCfg(dt=1 / hz, sweeps=20, solver=settings)
    sim = Simulation(model, cfg=cfg, cache_capacity=1 << 21)
    world, owner = sim.worlds[0], sim._solvers[0]
    all_q = world.positions()
    all_q[:n] = q
    all_v = np.zeros_like(all_q)
    all_v[:n] = v
    world.set_kinematics(all_q, all_v)
    world.set_targets(all_q)
    positions, velocities, plate_pose = [all_q], [all_v], [world.body_snapshot()["pose"][1]]
    contacts, shared, floor_load, plate_load = [(0, 0)], [0], [0.0], [0.0]
    n_layers = int(parts.max()) + 1
    stack_connections, load_paths = [np.zeros((n_layers, n_layers), dtype=np.int32)], [False]
    rhs_positions, rhs_history = [], []
    outer_steps = (0, 4, 9, 14, 19)
    status = 0
    for _ in range(frames):
        owner.integration.status[:, 2:].zero_()
        owner.begin_frame()
        eval_positions, forces = [], []
        for outer in range(20):
            owner.prepare_outer(int(outer == 0))
            if outer in outer_steps:
                eval_positions.append(owner.integration.aligned.clone())
                forces.append(owner.assembly.data.rhs.clone())
            owner.solve_outer(owner.final_accept if outer == 19 else None)
        owner.commit_frame()
        status = int(owner.integration.status[0, 2].item())
        if status or owner.assembly.data.diagnostic.numpy().any():
            status = status or 16
            break
        q_next, v_next = world.positions(), world.velocity.numpy()
        evaluation = np.stack([a.numpy()[:n, 0, :3] for a in eval_positions])
        force = np.stack([a.numpy().reshape(-1)[:3*n].reshape(n, 3) for a in forces])
        if not all(np.isfinite(a).all() for a in (q_next, v_next, evaluation, force)):
            status = 2
            break
        snapshot = world.contact_snapshot(forces_only=True)
        ids = snapshot["ids"]
        cloth = (ids >= 0) & (ids < n)
        mesh = snapshot["keys"][:, 0] >= 0
        normal_load = np.abs(np.einsum("ij,ij->i", snapshot["lam"], snapshot["normals"]))
        loaded = normal_load > 1e-6
        footprint = np.zeros(len(q_next), dtype=bool)
        footprint[:n] = (np.abs(q_next[:n, :2] - model.bodies[1].translation[:2]) <= width / 2).all(axis=1)
        bottom = ~mesh & cloth.any(axis=1) & footprint[ids[:, 0].clip(min=0)] & loaded
        upper = mesh & cloth.any(axis=1) & (ids >= n).any(axis=1) & loaded
        lower_ids = set(ids[bottom, 0])
        upper_ids = set(ids[upper][cloth[upper]])
        layers = np.where(cloth, parts[ids.clip(0, n - 1)], n_layers)
        lo = layers.min(axis=1)
        hi = np.where(cloth, layers, -1).max(axis=1)
        bridge = mesh & loaded & (ids < n).all(axis=1) & (hi > lo)
        pairs = np.zeros((n_layers, n_layers), dtype=np.int32)
        np.add.at(pairs, (lo[bridge], hi[bridge]), 1)
        floor_layers = set(parts[np.asarray(list(lower_ids), dtype=np.int32)])
        plate_layers = set(parts[np.asarray(list(upper_ids), dtype=np.int32)])
        edges = (pairs + pairs.T) > 0
        connected = np.zeros(n_layers, dtype=bool)
        connected[list(floor_layers)] = True
        for _ in range(n_layers - 1):
            connected |= edges[:, connected].any(axis=1)
        load_paths.append(bool(connected[list(plate_layers)].any()))
        stack_connections.append(pairs)
        contacts.append((int(bottom.sum()), int(upper.sum())))
        shared.append(len(lower_ids & upper_ids))
        floor_load.append(float(normal_load[bottom].sum()))
        plate_load.append(float(normal_load[upper].sum()))
        positions.append(q_next)
        velocities.append(v_next)
        plate_pose.append(world.body_snapshot()["pose"][1])
        rhs_positions.append(evaluation)
        rhs_history.append(force)
    contacts = np.asarray(contacts, dtype=np.int32)
    pressed = np.asarray(load_paths, dtype=bool)
    metrics = dict(source=path.name, source_frame=frame, source_split=source_meta["split"],
                   plate_mass_kg=mass, plate_width_m=width, dt=1/hz, outer=20, pcg_inner=10,
                   hybrid_dat=sim.pcg_options.hybrid_dat_coordinates, frames=len(positions),
                   sandwich_frames=int(pressed.sum()), shared_vertex_frames=int(np.count_nonzero(shared)),
                   max_plate_normal_load=float(max(plate_load)), terminal_status=status,
                   layers=int(parts.max()) + 1)
    if not pressed.any():
        return None, metrics
    arrays = dict(positions=np.stack(positions), velocities=np.stack(velocities), rest=rest,
                  triangles=faces, part_ids=parts, plate_vertices=model.bodies[1].points,
                  plate_triangles=model.bodies[1].triangles, plate_pose=np.stack(plate_pose),
                  contact_count=contacts, shared_vertices=np.asarray(shared), floor_load=np.asarray(floor_load),
                  plate_load=np.asarray(plate_load), layer_contact_count=np.stack(stack_connections), sandwich_frames=np.flatnonzero(pressed),
                  rhs_positions=np.stack(rhs_positions), rhs_history=np.stack(rhs_history),
                  rhs_outer_iteration=np.asarray(outer_steps), metadata=json.dumps({**metrics, "physics": source_meta["physics"]}))
    return arrays, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--roots", type=int, default=6)
    parser.add_argument("--frames", type=int, default=48)
    parser.add_argument("--hz", type=float, default=240)
    parser.add_argument("--seed", type=int, default=83)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    with (args.output / "manifest.jsonl").open("x", buffering=1) as log:
        for family in ("layered", "layered3", "layered4"):
            paths = sorted(args.source.glob(f"{family}-*-r.npz"))
            rng.shuffle(paths)
            for index, path in enumerate(paths[:args.roots]):
                mass = float(rng.uniform(2, 7))
                data, metrics = run(path, rng, args.frames, mass, args.hz)
                if data is not None:
                    name = f"pressed-{family}-{index:03d}.npz"
                    np.savez_compressed(args.output / name, **data)
                    metrics["file"] = name
                print(json.dumps(metrics), file=log)
                print(metrics, flush=True)


if __name__ == "__main__":
    main()
