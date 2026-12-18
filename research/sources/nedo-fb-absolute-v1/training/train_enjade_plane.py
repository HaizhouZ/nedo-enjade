"""Train NeDO on a procedural membrane with the enjade normal plane law."""
import argparse
import json
import math
from pathlib import Path
import random

import torch

from nedo.config import resolve_device
from nedo.nn.network import MIN_LOG_SCALE, LearnedOptimizer, MeshGraph
from nedo.state import History
from training.enjade_normal import evaluate_normal, plane_quadratic, recover_plane_force


def membrane(device, size=6):
    vertices = size**2
    grid = torch.arange(vertices, device=device).reshape(size, size)
    left = torch.cat((grid[:, :-1].flatten(), grid[:-1, :].flatten()))
    right = torch.cat((grid[:, 1:].flatten(), grid[1:, :].flatten()))
    graph = MeshGraph.build(torch.stack((torch.cat((left, right)), torch.cat((right, left)))), vertices)
    degree = torch.bincount(torch.cat((left, right)), minlength=vertices).float()
    axis = torch.linspace(-0.1, 0.1, size, device=device)
    x, z = torch.meshgrid(axis, axis, indexing="ij")
    rest = torch.stack((x.flatten(), torch.zeros(vertices, device=device), z.flatten()), 1)
    return graph, degree, left, right, rest


def solve_case(net, mesh, dt, stiffness, thickness, gap, width, iterations, optimizer=None, *,
               method="learned", use_context=False, curved=False):
    graph, degree, left, right, rest = mesh
    surface = 0.5 * thickness + gap
    amplitude = rest[:, 0] * 0.04
    if curved:
        amplitude = amplitude + 0.003 * torch.cos(30 * rest[:, 2]) * torch.cos(20 * rest[:, 0])
    current = rest.clone()
    current[:, 1] = surface + amplitude + 0.001
    inertial = current.clone()
    inertial[:, 1] -= 9.81 * dt**2
    candidate = current.clone()
    history = History.zeros(candidate[None], net.initial_scale)
    forces = torch.zeros_like(amplitude)
    pinned = torch.zeros_like(amplitude, dtype=torch.bool)
    inertia = 0.01 / dt**2
    bulk_diagonal = inertia + stiffness * degree
    compliance = bulk_diagonal.reciprocal()
    soft_width = torch.full_like(compliance, width)
    if method == "direct":
        diagonal = torch.diag(bulk_diagonal)
        diagonal[left, right] -= stiffness
        diagonal[right, left] -= stiffness

    def bulk(position):
        displacement = position - rest
        edge = displacement[left] - displacement[right]
        return 0.5 * (inertia * (position - inertial).square().sum() + stiffness * edge.square().sum())

    for _ in range(iterations):
        with torch.enable_grad():
            candidate = candidate.detach().requires_grad_()
            bulk_gradient, = torch.autograd.grad(bulk(candidate), candidate)
        surface_gap = candidate[:, 1].detach() - surface
        force, curvature, _ = evaluate_normal(surface_gap, forces, compliance, soft_width)
        gradient = bulk_gradient.clone()
        gradient[:, 1] -= force
        if method == "direct":
            step = torch.linalg.solve(diagonal, -gradient)
            step[:, 1] = torch.linalg.solve(diagonal + torch.diag(curvature), -gradient[:, 1])
        else:
            if method in ("jacobi", "jacobi_corrected"):
                total_diagonal = bulk_diagonal[:, None].expand_as(gradient).clone()
                total_diagonal[:, 1] += curvature
                jacobi_step = -gradient / total_diagonal
            if method == "jacobi":
                proposal_step = jacobi_step
            else:
                context = torch.stack((
                    (surface_gap / (0.5 * thickness)).asinh(),
                    (compliance / 1e-3).log(),
                ), dim=-1)[None]
                if not use_context:
                    context = torch.zeros_like(context)
                update, next_history = net(gradient=gradient[None], history=history, pinned=pinned,
                                           graph=graph, node_context=context)
                proposal_step = update[0]
                if method == "jacobi_corrected":
                    scale = jacobi_step.abs().amax()
                    proposal_step = jacobi_step + scale * (proposal_step / net.initial_scale).tanh()
            # Limit the proposal to the range of the frozen contact linearization.
            fraction = 0.005 / proposal_step.abs().amax().clamp_min(0.005)
            step = proposal_step * fraction
        proposal = candidate.detach() + step
        if optimizer is not None:
            # enjade freezes this force and tangent during the primal update.
            objective = bulk(proposal) + plane_quadratic(step[:, 1], force, curvature)
            optimizer.zero_grad(set_to_none=True)
            objective.div(gradient.square().mean().sqrt().clamp_min(1e-6)).backward()
            optimizer.step()
        forces = recover_plane_force(step[:, 1], force, curvature)
        candidate = proposal.detach()
        if method in ("learned", "jacobi_corrected"):
            history = History(
                next_history.last_gradient.detach(), step[None].detach(),
                (next_history.log_scale + fraction.log()).clamp_min(MIN_LOG_SCALE).detach(),
            )

    with torch.enable_grad():
        candidate.requires_grad_()
        residual, = torch.autograd.grad(bulk(candidate), candidate)
    _, _, fb = evaluate_normal(candidate[:, 1].detach() - surface, forces, compliance, soft_width)
    residual[:, 1] -= forces
    return {
        "dt": dt, "stiffness": stiffness, "thickness": thickness, "gap": gap, "soft_width": width,
        "force_balance_rms": float(residual.square().mean().sqrt()),
        "fb_rms": float(fb.square().mean().sqrt()),
        "min_surface_gap": float(candidate[:, 1].detach().min()) - surface,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--contact-context", action="store_true",
                        help="Expose thickness-normalized gap and log local compliance")
    parser.add_argument("--jacobi-correction", action="store_true",
                        help="Train the network to correct an enjade-tangent Jacobi step")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    device = resolve_device()
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    net = LearnedOptimizer(context_channels=2).to(device)
    with torch.no_grad():
        net.input_encoder[0].weight[:, -2:].zero_()
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-4)
    mesh = membrane(device)
    method = "jacobi_corrected" if args.jacobi_correction else "learned"
    cases = [
        (1 / 480, 25., 0.001, 0., 0.),
        (1 / 120, 100., 0.002, 0.0005, 0.00025),
        (1 / 30, 300., 0.003, 0.001, 0.001),
    ]
    with torch.no_grad():
        before = [solve_case(net, mesh, *case, 15, use_context=args.contact_context, method=method) for case in cases]
    for start in range(0, args.steps, 10):
        dt = math.exp(rng.uniform(math.log(1 / 480), math.log(1 / 30)))
        stiffness = math.exp(rng.uniform(math.log(10), math.log(1000)))
        thickness = rng.uniform(0.0005, 0.004)
        gap = 0. if rng.random() < 0.25 else rng.uniform(0., 0.002)
        width = 0. if rng.random() < 0.25 else rng.uniform(0.0001, 0.0012)
        solve_case(net, mesh, dt, stiffness, thickness, gap, width, min(10, args.steps - start), optimizer,
                   use_context=args.contact_context, method=method)
    with torch.no_grad():
        after = [solve_case(net, mesh, *case, 15, use_context=args.contact_context, method=method) for case in cases]
        reference = [solve_case(net, mesh, *case, 15, method="direct") for case in cases]
        jacobi = [solve_case(net, mesh, *case, 15, method="jacobi") for case in cases]
        holdout_mesh = membrane(device, 10)
        holdout = {
            name: [solve_case(net, holdout_mesh, *case, 15, method=name,
                              use_context=args.contact_context, curved=True) for case in cases]
            for name in (method, "jacobi", "direct")
        }
    args.output.mkdir(parents=True, exist_ok=False)
    torch.save({"network": net.state_dict(), "config": {"network": {
        "width": net.width, "depth": net.depth, "initial_scale": net.initial_scale,
        "context_channels": net.context_channels,
    }}, "step": args.steps, "experiment": "enjade_frictionless_plane",
        "contact_context": args.contact_context, "update_method": method}, args.output / "checkpoint.pt")
    report = json.dumps({"contact_context": args.contact_context, "seed": args.seed, "steps": args.steps,
                         "update_method": method, "before": before, "after": after,
                         "jacobi": jacobi, "direct_local_solve": reference, "holdout": holdout},
                        indent=2, allow_nan=False)
    (args.output / "metrics.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
