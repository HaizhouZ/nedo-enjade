"""Generate sustained moving-obstacle sequences with native enjade Hybrid DAT."""

import argparse
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import random

import numpy as np
from scipy.spatial.transform import Rotation

from enjade import ClothCfg, ShellMaterial, TriangleMeshCfg

from training.clothtransformer_online import draw_physics
from training.generate_enjade_corpus import grid, scene_for
from training.generate_enjade_tree import condition, native_histories


MOTIONS = (
    "orbit",
    "figure8",
    "brake",
    "bounce",
    "rock",
    "spin_reverse",
    "chirp",
    "layer_slip",
)


def drive(pattern, t, frequency, gain):
    """Rigid support trajectories, starting at the identity pose."""
    a = 2 * np.pi * frequency * t
    x, y, z, roll, pitch, yaw = np.zeros((6, len(t)), dtype=np.float64)
    if pattern == "orbit":
        x, y, z = 0.032 * np.sin(a), 0.032 * (1 - np.cos(a)), 0.007 * np.sin(2 * a)
    elif pattern == "figure8":
        x, y, yaw = 0.042 * np.sin(a), 0.022 * np.sin(2 * a), 0.22 * np.sin(a)
    elif pattern == "brake":
        x, y = 0.036 * np.tanh(2.4 * np.sin(a)), 0.018 * np.sin(0.5 * a)
    elif pattern == "bounce":
        z, x = 0.031 * np.sin(a) ** 4, 0.018 * np.sin(a)
    elif pattern == "rock":
        roll, pitch, z = (
            0.125 * np.sin(a),
            0.085 * np.sin(1.5 * a),
            0.009 * np.sin(0.5 * a),
        )
    elif pattern == "spin_reverse":
        yaw, y = 0.64 * np.sin(0.8 * a), 0.021 * np.sin(a)
    elif pattern == "chirp":
        sweep = 2 * np.pi * (0.35 * t + 0.24 * t * t)
        x, y, z = (
            0.023 * np.sin(sweep),
            0.014 * np.sin(0.5 * sweep),
            0.009 * np.sin(sweep),
        )
    elif pattern == "layer_slip":
        y, roll, yaw = 0.038 * np.sin(a), 0.075 * np.sin(a), 0.18 * np.sin(1.5 * a)
    else:
        raise ValueError(pattern)
    return gain * np.stack([x, y, z], 1), gain * np.stack([roll, pitch, yaw], 1)


def job(
    rng,
    physics_rng,
    seconds,
    index,
    layers,
    motion_scale,
    rotation="none",
    pattern=None,
):
    physics = condition(draw_physics(physics_rng), index % 3, rng)
    physics = replace(physics, hz=float(rng.choice((60, 90, 120))))
    if pattern:
        physics = replace(physics, hz=60.0)
    kind = "obstacle" if layers == 1 else f"layered{layers}"
    resolution = 33 if layers == 1 else (23 if layers == 2 else 19)
    scene, rest, faces, ids, pinned, materials = scene_for(
        kind, resolution, rng, physics
    )
    if layers > 1:
        support, support_faces = grid(13, 0.29)
        support[:, 2] = 0.02
        support[:, 2] += 0.007 * np.exp(-np.square(support[:, 0] / 0.055))
        support_material = ShellMaterial(thickness=1e-5)
        support_cfg = ClothCfg(
            geometry=TriangleMeshCfg(vertices=support, faces=support_faces),
            material=support_material,
            pin_where=lambda x, y, z: np.ones(len(x), dtype=bool),
            prescribed_collider=True,
        )
        scene = replace(scene, cloth={**scene.cloth, "support": support_cfg})
        faces = np.concatenate((faces, support_faces + len(rest)))
        rest = np.concatenate((rest, support))
        ids = np.concatenate((ids, np.full(len(support), layers, dtype=np.int32)))
        pinned = ids == layers
        materials.append(
            {
                "thickness": support_material.thickness,
                "young": support_material.young,
                "density": support_material.density,
                "bending_modulus": None,
            }
        )
    count = math.ceil(seconds * physics.hz)
    q = rest.copy()
    v = np.zeros_like(q)
    # Start slightly above the moving object. Opposing vertical and lateral
    # motion produces unloaded intervals as well as sliding contacts.
    q[~pinned, 2] += (q[pinned, 2].max() - q[~pinned, 2].min()) + rng.uniform(
        0.004, 0.008
    )
    phase = rng.uniform(0, 2 * np.pi, size=2)
    time = np.arange(count + 1, dtype=np.float32) / physics.hz
    frequency = rng.uniform(0.65, 1.25)
    angle = 2 * np.pi * frequency * time
    motion = np.zeros((count + 1, 3), dtype=np.float32)
    motion[:, 0] = (
        motion_scale
        * rng.uniform(0.025, 0.06)
        * (np.sin(angle + phase[0]) - np.sin(phase[0]))
    )
    motion[:, 2] = (
        motion_scale
        * rng.uniform(0.008, 0.022)
        * (np.cos(angle + phase[1]) - np.cos(phase[1]))
    )
    targets = np.broadcast_to(rest, (count, *rest.shape)).copy()
    if pattern:
        gain = motion_scale * rng.uniform(0.8, 1.1)
        motion, angles = drive(pattern, time, frequency, gain)
        center = rest[pinned].mean(axis=0)
        matrices = Rotation.from_euler("xyz", angles).as_matrix()
        driven = (
            (rest[pinned] - center) @ matrices.transpose(0, 2, 1)
            + center
            + motion[:, None]
        )
        angular_amplitude = float(np.linalg.norm(angles, axis=1).max())
        if pattern == "layer_slip":
            v[~pinned, 0] = np.where(ids[~pinned] % 2, -0.16, 0.16)
    elif rotation == "none":
        driven = rest[pinned][None] + motion[:, None]
        angular_amplitude = 0.0
    else:
        axis = np.array((0, 0, 1) if rotation == "yaw" else (0, 1, 0), dtype=np.float32)
        angular_amplitude = float(
            rng.uniform(0.18, 0.35) if rotation == "yaw" else rng.uniform(0.08, 0.16)
        )
        theta = angular_amplitude * np.sin(angle)
        matrices = (
            Rotation.from_rotvec(theta[:, None] * axis).as_matrix().astype(np.float32)
        )
        center = rest[pinned].mean(axis=0)
        driven = (
            (rest[pinned] - center) @ matrices.transpose(0, 2, 1)
            + center
            + motion[:, None]
        )
    targets[:, pinned] = driven[1:]
    v[pinned] = (driven[1] - driven[0]) * physics.hz
    metadata = dict(
        family="moving_obstacle" if layers == 1 else f"moving_support_{layers}_layers",
        root=index,
        depth=0,
        parent=None,
        parent_frame=None,
        cloth_layers=layers,
        split="val" if index % 8 == 0 else "train",
        dt=1 / physics.hz,
        physics=asdict(physics),
        materials=materials,
        drive_hz=frequency,
        rotation=rotation,
        angular_amplitude_rad=angular_amplitude,
        outer=20,
        pcg_inner=10,
    )
    if pattern:
        metadata.update(
            motion=pattern,
            motion_gain=gain,
            split="val" if index // len(MOTIONS) % 4 == 1 else "train",
        )
    return (scene, q, v, targets, 1 / physics.hz, count, ids), (
        rest,
        faces,
        ids,
        pinned,
        targets,
        metadata,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=4.0)
    parser.add_argument("--min-duration", type=float, default=4.0)
    parser.add_argument("--layers", type=int, choices=(1, 2, 3, 4), default=1)
    parser.add_argument("--roots", type=int, default=16)
    parser.add_argument("--parallel", type=int, default=8)
    parser.add_argument(
        "--rotation", choices=("none", "yaw", "pitch", "mixed"), default="none"
    )
    parser.add_argument("--patterns", action="store_true")
    parser.add_argument("--motion-scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=491)
    args = parser.parse_args()
    if args.seconds <= 0 or min(args.roots, args.parallel) <= 0:
        parser.error("Duration and counts must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    rng, physics_rng = np.random.default_rng(args.seed), random.Random(args.seed)
    with (args.output / "manifest.jsonl").open("x", buffering=1) as report:
        for start in range(0, args.roots, args.parallel):
            jobs, extras = zip(
                *(
                    job(
                        rng,
                        physics_rng,
                        args.seconds,
                        i,
                        args.layers,
                        args.motion_scale,
                        ("yaw" if i % 2 == 0 else "pitch")
                        if args.rotation == "mixed"
                        else args.rotation,
                        MOTIONS[i % len(MOTIONS)] if args.patterns else None,
                    )
                    for i in range(start, min(args.roots, start + args.parallel))
                ),
                strict=True,
            )
            for extra, (data, status, hybrid) in zip(
                extras, native_histories(jobs), strict=True
            ):
                rest, faces, ids, pinned, targets, meta = extra
                active = data["contact_count"] > 0
                entries = np.flatnonzero(active[1:] & ~active[:-1]) + 1
                exits = np.flatnonzero(~active[1:] & active[:-1]) + 1
                meta.update(
                    native_status=status,
                    hybrid_dat=hybrid,
                    frames=len(active),
                    duration_s=(len(active) - 1) * meta["dt"],
                    contact_frames=int(active.sum()),
                    entries=len(entries),
                    exits=len(exits),
                )
                if len(active) > 1:
                    error = (
                        data["positions"][1:, pinned]
                        - targets[: len(active) - 1, pinned]
                    )
                    meta["max_target_error_m"] = float(np.abs(error).max())
                internal = data["part_contact_count"][:, :-1, :-1].sum(axis=(1, 2))
                meta["interlayer_frames"] = int((internal > 0).sum())
                pair_active = data["part_contact_count"] > 0
                meta["pair_entries"] = int((pair_active[1:] & ~pair_active[:-1]).sum())
                meta["pair_exits"] = int((~pair_active[1:] & pair_active[:-1]).sum())
                tail = max(1, int(1 / meta["dt"]))
                speed = np.linalg.norm(data["velocities"][-tail:, ~pinned], axis=-1)
                meta["last_second_mean_cloth_speed_m_s"] = float(speed.mean())
                meta["tail_contact_count_range"] = int(
                    np.ptp(data["contact_count"][-tail:])
                )
                moving_contact = meta["pair_exits"] > 0 or (
                    meta["last_second_mean_cloth_speed_m_s"] > 0.005
                    and meta["tail_contact_count_range"] > 0
                )
                if (
                    len(entries)
                    and moving_contact
                    and meta["duration_s"] + 1e-9 >= args.min_duration
                    and (args.layers == 1 or meta["interlayer_frames"] > 0)
                ):
                    name = f"{meta['family']}-{meta['root']:04d}.npz"
                    if args.patterns:
                        name = meta["motion"] + "-" + name
                    np.savez_compressed(
                        args.output / name,
                        rest=rest,
                        triangles=faces,
                        pinned=pinned,
                        part_ids=ids,
                        targets=targets[: len(active) - 1],
                        contact_entries=entries,
                        contact_exits=exits,
                        **data,
                        metadata=json.dumps(meta),
                    )
                    meta["file"] = name
                print(json.dumps(meta), file=report)
                print(
                    meta["root"],
                    round(meta["duration_s"], 3),
                    len(entries),
                    len(exits),
                    status,
                    flush=True,
                )


if __name__ == "__main__":
    main()
