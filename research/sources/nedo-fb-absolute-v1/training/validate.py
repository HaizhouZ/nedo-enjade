"""Fixed-seed in-domain rollout checks for saved training weights."""
import copy
import math

import torch

from nedo.state import Control
from training.fb.yielding import pause_if_requested


@torch.no_grad()
def validate_checkpoint(checkpoint, network, build_case, cases=4, *, track_stretch=False):
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    evaluator = copy.deepcopy(network).eval()
    evaluator.load_state_dict(weights["network"])
    failures = 0
    frames = 0
    final_energies = []
    max_speed = 0.0
    max_position = 0.0
    peak_edge_p99 = 0.0
    for _ in range(cases):
        instance = build_case(evaluator)
        solver, state = instance.solver, instance.state
        for frame in range(instance.horizon):
            control = Control(instance.bodies[frame], instance.bodies[frame + 1])
            solver.prepare(state, control)
            for iteration in range(solver.config.iterations):
                pause_if_requested(torch.cuda.synchronize)
                if iteration and instance.needs_refresh(state.candidate):
                    state.collision_snapshot = solver.detect(state.candidate)
                inputs = solver.network_inputs(state, state.candidate)
                update, history = evaluator(**inputs)
                result = solver.evaluate_update(state, control, update, history,
                                                compute_energy=iteration + 1 == solver.config.iterations)
                solver.accept(state, result)
            solver.finish(state)
            speed = state.velocity.abs().amax()
            stats = torch.stack((state.positions.abs().amax(), speed, result.energy))
            if not bool(stats.isfinite().all()):
                failures += 1
                break
            if track_stretch:
                edge_p99 = float(torch.quantile(solver.model.edge_ratios(state.positions), 0.99))
                if not math.isfinite(edge_p99):
                    failures += 1
                    break
                peak_edge_p99 = max(peak_edge_p99, edge_p99)
            frames += 1
            max_position = max(max_position, float(stats[0]))
            max_speed = max(max_speed, float(speed))
            if frame + 1 == instance.horizon:
                final_energies.append(float(result.energy))
    return {
        "cases": cases, "finite_cases": cases - failures, "nonfinite_cases": failures,
        "frames": frames, "max_abs_position": max_position, "max_abs_velocity": max_speed,
        "mean_final_energy": (sum(final_energies) / len(final_energies) if final_energies else None),
        **({"peak_edge_p99": peak_edge_p99} if track_stretch else {}),
    }
