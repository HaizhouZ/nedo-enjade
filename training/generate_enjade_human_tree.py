"""Use recorded garment/body states to seed short native enjade human branches."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import random

import numpy as np

from enjade import ContactSettings, ShellMaterial
from training.clothtransformer_data import ClothTransformerClip, SUBSETS
from training.clothtransformer_online import draw_physics
from training.dlayers_data import DLayersClip
from training.enjade_legacy_data import VTOClip
from training.data import read_pickle
from training.generate_enjade_tree import condition, native_histories


def seeds(args):
    for filename in args.hints:
        with filename.open() as stream:
            for row in map(json.loads, stream):
                if row["status"] != 0:
                    continue
                if row.get("interlayer_contacts", 0):
                    path = args.dlayers / row["clip"]
                    if path.is_dir():
                        yield "human_layered", path, row["frame"]
                elif row.get("contacts", 0) and row["clip"].startswith(SUBSETS[0] + "/"):
                    yield "human_single", args.clothtransformer / row["clip"], row["frame"]

    if args.vto is not None:
        for path in sorted(args.vto.glob("tshirt_shape00_*.pkl")):
            raw = read_pickle(path)
            frame_time = float(raw["conf"]["frame_time"])
            last = len(raw["vertices"]) - 1 - int(np.ceil(args.min_seconds / frame_time))
            if last >= 3:
                for frame in (min(15, last), min(45, last), min(90, last)):
                    yield "human_vto", path, frame


def write_family(args, family, candidates, report, rng, physics_rng):
    pool = list(dict.fromkeys(candidates))
    rng.shuffle(pool)
    pending = []
    clips = {}
    val_clip = min(path for path, _ in pool) if len({path for path, _ in pool}) > 1 else None
    for root, (path, frame) in enumerate(pool[:args.roots]):
        if path not in clips:
            if family == "human_layered":
                clips[path] = DLayersClip(path, args.smpl)
            elif family == "human_vto":
                clips[path] = VTOClip(path, args.vto)
            else:
                clips[path] = ClothTransformerClip(path)
        clip = clips[path]
        base = draw_physics(physics_rng)
        if args.min_seconds:
            base = replace(base, hz=float(rng.choice((60, 90, 120))))
            if frame + args.min_seconds / clip.source_dt > len(clip.positions) - 1:
                continue
        meshes = [*clip.layers, clip.collider] if family == "human_layered" else [clip.cloth, clip.collider]
        offsets = np.cumsum([0, *[len(mesh.vertices) for mesh in meshes]])
        parts = np.repeat(np.arange(len(meshes), dtype=np.int32), np.diff(offsets))
        faces = np.concatenate([mesh.faces + offset for mesh, offset in zip(meshes, offsets[:-1], strict=True)])
        rest = np.concatenate([mesh.vertices for mesh in meshes])
        q, v, _ = clip.timestep(frame, 1 / base.hz)
        pending.append((root, "r", base, path, frame, clip, meshes, rest, faces, parts, q, v, None, None))
    for depth in range(args.depth):
        children = []
        for offset in range(0, len(pending), args.parallel):
            chunk = pending[offset:offset + args.parallel]
            jobs, metadata, prepared = [], [], []
            for root, tag, base, path, frame, clip, meshes, rest, faces, parts, q, v, parent, parent_frame in chunk:
                phys = condition(base, depth, rng)
                material = ShellMaterial(thickness=phys.thickness, density=phys.density, young=phys.young,
                    bending_modulus=phys.young * phys.thickness**3 * phys.bending_scale / (12 * (1 - 0.3**2)))
                contact = ContactSettings(normal_form="fb", radius=phys.gap, margin=phys.gap,
                                          soft_contact_width=phys.fb_width, stiffness=phys.stiffness,
                                          friction=phys.friction, capacity=65536)
                scene = clip.scene(material=material, contact=contact)
                pinned = parts == len(meshes) - 1
                steps = int(np.ceil(args.min_seconds * phys.hz)) if args.min_seconds else args.steps
                times = frame + np.arange(1, steps + 1) / (phys.hz * clip.source_dt)
                times = times[times <= len(clip.positions) - 1]
                if not len(times):
                    continue
                count = len(times)
                targets = np.repeat(q[None], count, axis=0)
                if family in ("human_layered", "human_vto"):
                    targets[:, pinned] = clip.body_at(times)
                else:
                    left = times.astype(np.int64)
                    right = np.minimum(left + 1, len(clip.targets) - 1)
                    fraction = (times - left).astype(np.float32)[:, None, None]
                    targets[:, pinned] = clip.targets[left] + fraction * (clip.targets[right] - clip.targets[left])
                jobs.append((scene, q, v, targets, 1 / phys.hz, count, parts))
                metadata.append((phys, pinned, targets))
                prepared.append((root, tag, base, path, frame, clip, meshes, rest, faces, parts, q, v, parent, parent_frame))
            for task, (phys, pinned, targets), (data, status, hybrid) in zip(prepared, metadata, native_histories(jobs) if jobs else (), strict=True):
                root, tag, base, path, frame, clip, meshes, rest, faces, parts, q, v, parent, parent_frame = task
                pairs = data["part_contact_count"]
                hit = (pairs[:, :-1, :-1].sum(axis=(1, 2)) > 0 if family == "human_layered"
                       else data["contact_count"] > 0)
                usable = np.flatnonzero(hit)
                data["contact_count"] = (pairs[:, :-1, :-1].sum(axis=(1, 2)) if family == "human_layered"
                                         else data["contact_count"])
                meta = dict(family=family, root=root, depth=depth, parent=parent, parent_frame=parent_frame,
                            source_clip=path.name, source_frame=frame, split="val" if path == val_clip else "train",
                            dt=1 / phys.hz, physics=asdict(phys), outer=20, pcg_inner=10,
                            hybrid_dat=hybrid, terminal_status=status, frames=len(data["positions"]),
                            contact_frames=len(usable), body_driver="recorded_geometry")
                meta["duration_s"] = len(data["rhs_history"]) / phys.hz
                if len(usable) and len(data["rhs_history"]) and meta["duration_s"] + 1e-9 >= args.min_seconds:
                    name = f"{family}-{root:04d}-{tag}.npz"
                    np.savez_compressed(args.output / name, rest=rest, triangles=faces, part_ids=parts,
                                        pinned=pinned, targets=targets[:len(data["rhs_history"])], **data,
                                        metadata=json.dumps(meta))
                    meta["file"] = name
                    if depth + 1 < args.depth:
                        for child in range(args.fanout):
                            index = int(rng.choice(usable))
                            children.append((root, f"{tag}{child}", base, path, frame + index / (phys.hz * clip.source_dt), clip, meshes,
                                             rest, faces, parts, data["positions"][index],
                                             data["velocities"][index], name, index))
                print(json.dumps(meta), file=report)
        print(family, depth, "proposals", len(pending), "next", len(children), flush=True)
        pending = children


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hints", nargs="+", type=Path, default=[])
    parser.add_argument("--dlayers", type=Path, default=Path(".cache/dlayers/data/demo/data"))
    parser.add_argument("--clothtransformer", type=Path, default=Path(".cache/clothtransformer"))
    parser.add_argument("--vto", type=Path)
    parser.add_argument("--min-seconds", type=float, default=0.0)
    parser.add_argument("--smpl", type=Path, default=Path(".cache/data/smpl"))
    parser.add_argument("--roots", type=int, default=6)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument("--fanout", type=int, default=2)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rng, physics_rng = np.random.default_rng(args.seed), random.Random(args.seed)
    groups = {}
    for family, path, frame in seeds(args):
        groups.setdefault(family, []).append((path, frame))
    with (args.output / "manifest.jsonl").open("x", buffering=1) as report:
        for family, candidates in groups.items():
            write_family(args, family, candidates, report, rng, physics_rng)


if __name__ == "__main__":
    main()
