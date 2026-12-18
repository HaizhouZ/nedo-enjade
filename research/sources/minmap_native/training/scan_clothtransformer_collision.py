"""Find the first native cloth–object contact and audit neighboring windows."""

import argparse
import json
from pathlib import Path

import numpy as np

from enjade import ContactSettings, ShellMaterial, Simulation, SimulationCfg
from enjade.common.fields import Field
from training.clothtransformer_data import ClothTransformerClip, SUBSETS


class Probe:
    def __init__(self, clip, hz, margin, *, thickness=0.001, gap=0.0005, fb_width=0.0001, material=None, friction=0.5, stiffness=1e3,
                 check_assembly=True, hybrid_dat=None, cold_reseed=False, quadratic=False, solver_cfg=None, cache_slack=None):
        self.clip, self.hz = clip, hz
        self.check_assembly = check_assembly
        self.cold_reseed = cold_reseed
        self.quadratic = quadratic
        self.fixed_np = None
        cfg = SimulationCfg(dt=1 / hz, sweeps=1)
        cfg.solver.linesearch = False
        cfg.solver.hybrid_dat_coordinates = hybrid_dat
        if solver_cfg is not None:
            cfg = solver_cfg
        contact = ContactSettings(normal_form="minmap", capacity=65536, margin=margin,
                                  radius=gap, soft_contact_width=fb_width,
                                  friction=friction, stiffness=stiffness)
        if hasattr(clip, "friction_pairs"):
            from training.pair_contact import configure
            configure(contact, clip, cfg)
        material = material or ShellMaterial(thickness=thickness)
        self.sim = Simulation(clip.scene(material=material, contact=contact), cfg=cfg, cache_capacity=1 << 20, cache_slack=cache_slack)
        self.world = self.sim.worlds[0]
        self.owner = self.sim._solvers[0]
        owner = self.owner
        assert abs(int(owner.integration.integers[0,Field.contact_normal_form].item())) == 1, "expected MinMap on device"
        history = owner.contact.history
        self.history = history
        scratch = (history.response_heads, history.response_geometry, history.free)
        if cold_reseed:
            search = owner.dat.search_data
            search_fields = ("State", "Sizes", "Heads", "Lengths", "Counts", "Mask", "Changed",
                             "DependencyMask", "Free", "Pages", "control", "coverage")
            scratch = (*history.buffers(),
                       *(getattr(search, name) for name in search_fields if hasattr(search, name)))
        assembly_start = len(scratch)
        if quadratic:
            assembly = owner.assembly
            # Row intervals and allocator state persist between outer solves.
            # Restore their original pairing before loading a different frame.
            data = assembly.data
            scratch = (*scratch, assembly.local.contact_offsets, data.rows,
                       data.contact_ends, data.contact_sources, data.reserve, data.arena,
                       data.row_arena, data.bits, data.degrees, data.bounds)
        self.scratch = [(array, array.clone()) for array in scratch]
        self.assembly_scratch = self.scratch[assembly_start:]
        flags = int(owner.integration.integers[0, Field.particle_flags].item())
        n = len(clip.labels) if hasattr(clip, "labels") else len(clip.cloth.vertices) + len(clip.collider.vertices)
        self.collider = (owner.integration.integers[0, flags:flags + n].numpy() & 2) != 0
        self.fixed_np = self.collider.copy()
        if hasattr(clip, "second_layer_start"):
            self.collider[clip.second_layer_start:] = True

    def prepare(self, frame, *, upload=None):
        owner, history = self.owner, self.history
        for array, clean in self.scratch:
            array.copy_(clean)
        for array in (history.control, owner.plane.data.active, owner.plane.data.state):
            array.zero_()
        history.free_count.fill_(history.free.shape[-1])
        history.order_rank.fill_(-1)
        owner.integration.status[:, 2:].zero_()
        q, v, target = self.clip.timestep(frame, 1 / self.hz)
        if upload is None:
            self.world.set_kinematics(q, v)
            self.world.set_targets(target)
        else:
            upload(q, v, target)
        owner.begin_frame()
        if self.check_assembly:
            owner.prepare_outer(1)
        elif self.cold_reseed and not self.quadratic:
            from training.enjade_cloth_gradient import refresh_cloth_force

            refresh_cloth_force(owner, 1)
        else:
            owner.refresh_outer(1)

    def __call__(self, frame, *, check_contacts=True):
        self.prepare(frame)
        owner, history = self.owner, self.history
        if not check_contacts:
            return {"frame": frame, "hz": self.hz, "status": int(owner.integration.status[0, 2].item())}
        _, rows, status = owner.integration.status[0, :3].numpy()
        count = layer_count = 0
        if rows:
            slots = history.rows[0, :min(rows, history.rows.shape[-1])].numpy()
            active = slots[slots >= 0]
            if active.size:
                ids = history.ids[0, :, :int(active.max()) + 1].numpy()[:, active]
                valid = ids >= 0
                fixed = self.collider[ids.clip(min=0)]
                count = int(((valid & fixed).any(axis=0) & (valid & ~fixed).any(axis=0)).sum())
                if hasattr(self.clip, "labels"):
                    labels = self.clip.labels[ids.clip(min=0)]
                    cloth = valid & (labels > 0)
                    lo = np.where(cloth, labels, self.clip.labels.max() + 1).min(axis=0)
                    hi = np.where(cloth, labels, 0).max(axis=0)
                    layer_count = int((hi > lo).sum())
        result = {"frame": frame, "hz": self.hz, "status": int(status), "object_contacts": count}
        if hasattr(self.clip, "labels"):
            result["interlayer_contacts"] = layer_count
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--margin", type=float, default=0.0005)
    parser.add_argument("--thickness", type=float, default=0.001)
    parser.add_argument("--gap", type=float, default=0.0005)
    parser.add_argument("--fb-width", type=float, default=0.0001)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error("--shard must be between 0 and --shards - 1")
    if not (args.thickness > 0 and 0 <= args.fb_width <= args.gap <= args.margin):
        parser.error("Require positive thickness and 0 <= fb width <= gap <= margin")
    physics = dict(thickness=args.thickness, gap=args.gap, fb_width=args.fb_width)
    paths = sorted((args.root / SUBSETS[1]).glob("sim_*.npz"))
    if not paths:
        parser.error("No diverse object trajectories found")
    done = set()
    if args.resume and args.resume.exists():
        with args.resume.open() as records:
            done = {record["clip"] for record in map(json.loads, records) if "error" not in record}
    for path in paths[:args.limit][args.shard::args.shards]:
        if path.name in done:
            continue
        try:
            clip = ClothTransformerClip(path)
            probe = Probe(clip, 120, args.margin, **physics)
            last = len(clip.positions) - 2
            onset = next((frame for frame in range(1, last + 1)
                          if probe(frame)["object_contacts"]), None)
            del probe
            windows = []
            if onset is not None:
                for hz in (480, 120, 30):
                    probe = Probe(clip, hz, args.margin, **physics)
                    windows.extend(probe(frame) for frame in
                                   range(max(1, onset - 3), min(len(clip.positions) - 3, onset + 12) + 1))
                    del probe
            record = {"clip": path.name, "onset": onset, "windows": windows}
        except (ValueError, RuntimeError) as error:
            record = {"clip": path.name, "error": str(error)}
        print(json.dumps({**record, "physics_m": {**physics, "margin": args.margin}}), flush=True)


if __name__ == "__main__":
    main()
