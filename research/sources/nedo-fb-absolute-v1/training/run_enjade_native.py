"""Run the same thick, frictional two-layer scene with PCG or NeDO proposals."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from nedo.nn.network import LearnedOptimizer
from training.enjade_native import EnjadePrimalUpdate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=30)
    parser.add_argument("--resolution", type=int, default=25)
    parser.add_argument("--train", action="store_true", help="Train on the assembled native quadratic")
    parser.add_argument("--verify-matrix", action="store_true",
                        help="Compare the training matvec to PCG's native residual")
    args = parser.parse_args()
    if args.frames < 1 or args.resolution < 3:
        parser.error("Expected at least one frame and three vertices per side")

    from enjade import ClothCfg, ClothGridCfg, ContactSettings, PlaneCfg, SceneCfg, ShellMaterial
    from enjade import Simulation, SimulationCfg

    device = torch.device("cuda", torch.cuda.current_device())
    checkpoint = torch.load(args.weights, map_location="cpu", weights_only=True)
    network = LearnedOptimizer(**checkpoint["config"]["network"]).to(device).eval()
    network.load_state_dict(checkpoint["network"])
    results = {}
    for method in ("pcg", "nedo"):
        geometry = ClothGridCfg(vertices_per_side=args.resolution, size=0.24)
        material = ShellMaterial(thickness=0.001)
        scene = SceneCfg(
            planes={"floor": PlaneCfg()},
            cloth={
                "lower": ClothCfg(geometry=geometry, material=material, position=(0., 0., 0.012)),
                "upper": ClothCfg(geometry=geometry, material=material, position=(0., 0., 0.017)),
            },
            contact=ContactSettings(normal_form="fb", self_contact=True, friction=0.5,
                                    margin=0.0005, soft_contact_width=0.0001),
        )
        cfg = SimulationCfg(dt=1 / 120, sweeps=15)
        cfg.solver.hybrid_dat_coordinates = None
        sim = Simulation(scene, cfg=cfg, cache_capacity=1048576)
        world = sim.worlds[0]
        n = world.model.soft_vertex_count
        rows = world.model.surface_triangles
        faces = torch.as_tensor(rows.numpy() if hasattr(rows, "numpy") else rows,
                                dtype=torch.long, device=device)
        edges = torch.cat((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
        edges = edges.sort(dim=1).values.unique(dim=0)
        vertices = torch.arange(n, device=device)
        edges = torch.cat((edges, edges.flip(1), torch.stack((vertices, vertices), dim=1))).T.contiguous()
        optimizer = (torch.optim.AdamW(network.parameters(), lr=1e-4)
                     if method == "nedo" and args.train else None)
        learned = (EnjadePrimalUpdate(sim, network, edges, torch.zeros(n, dtype=torch.bool, device=device),
                                      max_step=0.005, optimizer=optimizer) if method == "nedo" else None)
        matrix_error = []
        if method == "pcg" and args.verify_matrix:
            from training.enjade_matrix import apply_cloth_matrix

            pcg = sim._solvers[0].pcg
            native_solve = pcg.solve

            def checked_solve():
                native_solve()
                rhs = torch.from_dlpack(pcg.assembly.rhs).reshape(n, 3)
                step = torch.from_dlpack(pcg.soft_result).reshape(n, 3)
                native = torch.from_dlpack(pcg.workspace.residual).reshape(n, 3)
                calculated = rhs - apply_cloth_matrix(pcg.assembly, step)
                error = (calculated - native).abs().amax() / rhs.abs().amax().clamp_min(1e-6)
                matrix_error.append(float(error))

            pcg.solve = checked_solve
        start = time.perf_counter()
        peak_mesh_contacts = 0
        peak_plane_contacts = 0
        peak_tangential_force = 0.0
        for _ in range(args.frames):
            if learned is not None:
                learned.begin_frame()
            sim.step()
            snapshot = world.contact_snapshot(forces_only=True)
            keys = snapshot["keys"][:, 0]
            peak_mesh_contacts = max(peak_mesh_contacts, int((keys >= 0).sum()))
            peak_plane_contacts = max(peak_plane_contacts, int((keys < 0).sum()))
            normal = snapshot["normals"]
            force = snapshot["lam"]
            tangent = force - (normal * force).sum(axis=1, keepdims=True) * normal
            peak_tangential_force = max(peak_tangential_force,
                                        float(np.linalg.norm(tangent, axis=1).max(initial=0.0)))
        elapsed = time.perf_counter() - start
        positions = torch.as_tensor(world.positions())
        if not torch.isfinite(positions).all():
            raise RuntimeError(f"{method}: nonfinite positions")
        height = float(positions[:, 2].min())
        results[method] = {"frames": args.frames, "vertices": n, "seconds_with_diagnostics": elapsed,
                           "min_height_m": height,
                           "peak_mesh_contacts": peak_mesh_contacts,
                           "peak_plane_contacts": peak_plane_contacts,
                           "peak_tangential_force": peak_tangential_force,
                           **({"proposals": learned.calls} if learned else {})}
        if matrix_error:
            results[method]["matrix_max_relative_residual_error"] = max(matrix_error)
            if max(matrix_error) > 5e-4:
                raise RuntimeError("Frozen matrix action did not match the native PCG residual")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results["training"] = args.train
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    if args.train:
        torch.save({"network": network.state_dict(), "config": checkpoint["config"],
                    "step": results["nedo"]["proposals"]}, args.output.with_suffix(".pt"))
    print(args.output.read_text())


if __name__ == "__main__":
    main()
