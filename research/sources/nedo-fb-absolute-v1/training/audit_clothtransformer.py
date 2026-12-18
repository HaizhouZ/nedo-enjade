"""Report which recorded ClothTransformer states pass native enjade FB/DAT."""

import argparse
import json
from pathlib import Path

from enjade import ContactSettings, ShellMaterial, Simulation, SimulationCfg
from training.clothtransformer_data import ClothTransformerClip, SUBSETS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--frames", nargs="+", type=int, default=(1, 60, 120, 180))
    parser.add_argument("--hz", nargs="+", type=int, default=(480, 120, 30))
    parser.add_argument("--clips-per-subset", type=int)
    parser.add_argument("--margin", type=float, help="Contact surface margin in metres")
    parser.add_argument("--thickness", type=float, default=0.001, help="Cloth thickness in metres")
    args = parser.parse_args()
    material = ShellMaterial(thickness=args.thickness)
    contact = ContactSettings(normal_form="fb", self_contact=True, capacity=65536, margin=args.margin)
    for subset in SUBSETS:
        paths = sorted((args.root / subset).glob("sim_*.npz"))
        if not paths:
            parser.error(f"No trajectories in {args.root / subset}")
        for path in paths[:args.clips_per_subset]:
            clip = ClothTransformerClip(path)
            for frame in args.frames:
                for hz in args.hz:
                    q, v, target = clip.timestep(frame, 1 / hz)
                    cfg = SimulationCfg(dt=1 / hz, sweeps=1)
                    cfg.solver.hybrid_dat_coordinates = None
                    sim = Simulation(clip.scene(material=material, contact=contact), cfg=cfg, cache_capacity=1 << 20)
                    world = sim.worlds[0]
                    world.set_kinematics(q, v)
                    world.set_targets(target)
                    owner = sim._solvers[0]
                    owner.begin_frame()
                    owner.prepare_outer(1)
                    print(json.dumps({
                        "clip": str(path.relative_to(args.root)),
                        "frame": frame, "hz": hz,
                        "status": int(owner.integration.status[0, 2].item()),
                        "contacts": int(owner.contact.history.control[0, 1].item()),
                    }), flush=True)


if __name__ == "__main__":
    main()
