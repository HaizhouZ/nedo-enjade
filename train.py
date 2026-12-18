"""Train the public NeDO network by minimizing incremental potential on SMPL clips."""
import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, replace
from functools import partial
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch

from nedo.collision.body import BodyContactQuery
from nedo.config import load_config, resolve_device
from nedo.model import ModelBuilder
from nedo.nn.network import LearnedOptimizer, MeshGraph
from nedo.solver.solver import Solver
from nedo.state import Control, State
from training.batch import packed_updates
from training.fb.yielding import pause_if_requested, requested
from training.batched_muon import BatchedMuon
from training.contact_batch import ContactBatch
from training.data import Body, apply_motion_windows, load_garments, load_motions
from training.encoder_graph import EncoderGraph
from training.device_step import DeviceStep
from training.optimizer_graph import OptimizerGraph
from training.run_monitor import RunMonitor
from training.validate import validate_checkpoint
from training.skinning_cache import SkinningCache
from training.triton_features import normalize_proposal_gradients, packed_node_features
from training.triton_graph import SymmetricTritonGraph
from training.triton_layer_norm import fuse_layer_norms
from training.triton_motion import ResidentMotion
from training.triton_physics import TensorPhysics, batch_gradient


@contextmanager
def tf32_matmul():
    precision = torch.backends.cuda.matmul.fp32_precision
    torch.backends.cuda.matmul.fp32_precision = "tf32"
    try:
        yield
    finally:
        torch.backends.cuda.matmul.fp32_precision = precision


@dataclass
class Instance:
    solver: Solver
    state: State
    bodies: torch.Tensor
    horizon: int
    refresh_needed: bool = False
    device_counters: torch.Tensor | None = None

    def iteration_inputs(self, refresh, *, compute_gradient=True, contact_batch=None):
        solver, state = self.solver, self.state
        frame = state.frame
        control = Control(self.bodies[frame], self.bodies[frame + 1])
        if state.candidate is None:
            if contact_batch is None:
                solver.prepare(state, control)
            else:
                solver.prepare(state, control, detect_contacts=contact_batch.detect)
        elif refresh:
            state.collision_snapshot = (solver.detect(state.candidate) if contact_batch is None
                                        else contact_batch.detect(solver, state, state.candidate))

        if compute_gradient:
            return solver.network_inputs(state, state.candidate), control
        return {"history": state.history, "pinned": solver.model.pinned, "graph": solver.graph}, control

    def proposal(self, control, update, history, measure, *, compute_gradient=True, contact_scale=1.):
        solver, state = self.solver, self.state
        result = solver.evaluate_update(
            state, control, update, history, compute_energy=measure,
            body_stiffness=solver.model.config.body_contact_stiffness * contact_scale,
            cloth_stiffness=solver.model.config.cloth_contact_stiffness * contact_scale)
        gradient = None
        if compute_gradient:
            gradient = solver.network_inputs(state, result.positions.detach())["gradient"][0]

        return result, gradient

    def needs_refresh(self, positions):
        state = self.state
        settings = self.solver.config
        displacement = positions - state.collision_snapshot.reference
        threshold = settings.query_radius * settings.dat_gamma / 2
        return displacement.square().sum(dim=1).amax() > threshold ** 2


def normalize_proposals(proposals, measure):
    gradients, checks = [], []
    for result, gradient in proposals:
        rms = gradient.square().mean().sqrt().clamp_min(1e-12)
        valid = torch.isfinite(result.positions).all() & torch.isfinite(rms)
        if measure:
            valid = valid & torch.isfinite(result.energy)
        gradients.append(gradient / rms)
        checks.append(valid)
    return gradients, torch.stack(checks)


class TrainingGeometry:
    def __init__(self, topology_transform, skinning_cache, bvh_leaf_size, bvh_width, cute_body, cute_energy,
                 contact_graph):
        self.topology_transform = topology_transform
        self.skinning_cache = skinning_cache
        self.bvh_leaf_size = bvh_leaf_size
        self.bvh_width = bvh_width
        self.cute_body = cute_body
        self.cute_energy = cute_energy
        self.contact_graph = contact_graph
        self.garments = {}
        self.body_queries = {}

    def solver(self, garment, model, network, body_faces, settings):
        graph, detector = self.garments.get(garment.name, (None, None))
        # Training queries are sequential on one stream. Each returns its own
        # contact tensors, so later queries may safely reuse the BVH and grid.
        body_query = self.body_queries.get(garment.gender)
        if body_query is None:
            if self.cute_body:
                from training.cute_bvh import CuTeBodyQuery

                body_query = CuTeBodyQuery(body_faces, self.bvh_leaf_size or 4, self.bvh_width)
            elif self.bvh_leaf_size is not None:
                body_query = BodyContactQuery(body_faces, bvh_leaf_size=self.bvh_leaf_size)
        energy = TensorPhysics(model) if self.cute_energy else None
        solver = Solver(model, network, body_faces, config=settings, graph=graph, detector=detector,
                        body_query=body_query, energy=energy)
        if graph is None:
            if self.topology_transform is not None:
                solver.graph = self.topology_transform(solver.graph)
            self.garments[garment.name] = solver.graph, solver.detector
        self.body_queries[garment.gender] = solver.body_query
        return solver


RANDOM_DT_HZ = (30, 480)
VALIDATION_DT_HZ = (30, 45, 60, 90, 120, 180, 240, 300, 360, 480)
VALIDATION_SECONDS = 4 / 30


def make_instance(step, config, network, garments, motions, bodies, builders, rng, geometry, *, dt=None,
                  validation_horizon=None):
    garment = rng.choice(garments)
    motion = rng.choice(motions)
    newest = min(step // 5000, 7)
    horizon = 2 ** rng.randint(max(0, newest - 5), newest)
    physics = config.physics
    if dt is not None:
        physics = replace(physics, dt=dt)
        if validation_horizon is not None:
            horizon = validation_horizon
        # Keep every sampled frame inside the real motion instead of holding its final pose.
        available_steps = math.floor((len(motion.rotations) - 1) / (dt * motion.fps) + 1e-9)
        horizon = min(horizon, available_steps)
        if horizon < 1:
            raise ValueError(f"Motion {motion.name} is too short for dt={dt}")
    last_start = max(0, len(motion.rotations) - 1 - horizon * physics.dt * motion.fps)
    start = rng.uniform(0, last_start)
    positions, vertices = bodies[garment.gender].clip(
        garment, motion, start, horizon, physics.dt, rng, skinning_cache=geometry.skinning_cache)
    material = replace(config.material, density=rng.uniform(0.1, 1.0),
                       tri_ke=rng.uniform(5, 25), tri_ka=rng.uniform(10, 50),
                       edge_ke=rng.uniform(1e-6, 0.005), friction=rng.uniform(0.1, 1.5))
    settings = replace(config.solver, iterations=rng.choice((10, 20, 30)), dat=False,
                       cuda_graph=geometry.contact_graph)
    model = builders[garment.name].build(
        material, physics, filter_rings=settings.filter_rings)
    solver = geometry.solver(garment, model, network, bodies[garment.gender].faces, settings)
    return Instance(solver, State(positions, torch.zeros_like(positions)), vertices, horizon)


def train(args, topology_transform=None):
    device = resolve_device()
    if args.limit_memory:
        memory = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1., (16 * 2**30) / memory), device)
    run_steps = args.stop_after if args.stop_after is not None else args.steps
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    config = load_config(args.config)
    recipe = {k: getattr(args, k) for k in ("head_norm", "official_optim", "contact_ramp", "stretch_reset")}
    dt_sampling = {"distribution": "log_uniform", "hz": list(RANDOM_DT_HZ)} if args.random_dt else None
    dt_rng = random.Random(args.seed + 24697)
    manifest = args.garments.read_text().splitlines()
    garments = load_garments(args.data, [line for line in manifest if line.strip()], device)
    builders = {g.name: ModelBuilder(g.rest, g.faces, allow_nonmanifold=True) for g in garments}
    motions = load_motions(args.data, args.amass)
    motion_windows = None
    if args.motion_windows is not None:
        motion_windows = json.loads(args.motion_windows.read_text())
        motions = apply_motion_windows(motions, motion_windows)
    if args.resident_motion:
        motions = [ResidentMotion(motion, device) for motion in motions]
    bodies = {gender: Body(args.data / "smpl" / f"{gender}.npz", device)
              for gender in sorted({garment.gender for garment in garments})}

    network = LearnedOptimizer(**asdict(config.network)).to(device)
    packed = args.packed or args.triton or args.jax or args.cugraph_pyg
    graph_type = SymmetricTritonGraph if args.triton else MeshGraph
    cute_energy = args.cute_body and args.cute_contact
    feature_builder = packed_node_features if args.triton else None
    cute_contact = None
    if args.cute_contact:
        from training.cute_contact import contact_gradients

        cute_contact = partial(contact_gradients, threads=args.cute_block_size)
    network_matmul = tf32_matmul if args.tf32 else nullcontext
    if args.cugraph_pyg:
        from training.pyg_graph import PyGSparseGraph

        graph_type = PyGSparseGraph
    network_forward = network
    if args.fused_layer_norm:
        fuse_layer_norms(network)
    encoder_graph = EncoderGraph(network) if args.encoder_graph else None
    encode = encoder_graph if encoder_graph is not None else network.encode
    if args.jax:
        from training.jax_encoder import JaxEncoder

        encode = JaxEncoder(network)
    if args.compile:
        if packed:
            encode = torch.compile(encode, dynamic=True)
        else:
            network_forward = torch.compile(network, dynamic=True)
    outputs = {id(p) for head in (network.direction_head, network.scale_head)
               for p in head[-1].parameters()} if args.official_optim else set()
    matrices, vectors = [], []
    for p in network.parameters():
        (matrices if p.ndim == 2 and id(p) not in outputs else vectors).append(p)
    muon_kwargs = dict(weight_decay=1e-6, adjust_lr_fn="match_rms_adamw") if args.official_optim else {}
    adam_kwargs = dict(weight_decay=1e-6) if args.official_optim else {}
    muon = BatchedMuon if args.batched_muon else torch.optim.Muon
    if args.optimizer_graph:
        optimizers = (
            muon(matrices, **muon_kwargs, lr=torch.tensor(1e-4, device=device)),
            torch.optim.AdamW(vectors, **adam_kwargs, lr=torch.tensor(1e-4, device=device), fused=True, capturable=True),
        )
        for optimizer in optimizers:
            optimizer.param_groups[0]["initial_lr"] = 1e-4
        schedules = [torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda step: 0.001 + 0.999 * (1 + math.cos(math.pi * step / args.steps)) / 2)
            for optimizer in optimizers]
        optimizer_graph = OptimizerGraph(optimizers, matrices + vectors, device)
    else:
        optimizers = (muon(matrices, **muon_kwargs, lr=1e-4), torch.optim.AdamW(vectors, **adam_kwargs, lr=1e-4, fused=True))
        schedules = [torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=1e-7)
                     for opt in optimizers]
        optimizer_graph = None
    device_step = DeviceStep(device, args.encoder_graph, args.batch_size) if args.device_step else None
    conditional_optimizer = (device_step is not None and optimizer_graph is not None
                             and hasattr(optimizer_graph.graph, "begin_capture_to_if_node"))
    overflow = torch.zeros((), device=device)
    identity = torch.ones_like(overflow)
    start_step = 0
    if args.resume_checkpoint is not None:
        checkpoint = torch.load(args.resume_checkpoint, map_location="cpu", weights_only=True)
        start_step = checkpoint["step"]
        if not 0 < start_step < run_steps or checkpoint["config"] != asdict(config):
            raise ValueError("Checkpoint step or configuration does not match this run")
        if checkpoint.get("recipe", dict.fromkeys(recipe, False)) != recipe:
            raise ValueError("Training recipe mismatch")
        if checkpoint.get("dt_sampling") != dt_sampling:
            raise ValueError("Checkpoint dt sampling does not match this run")
        if dt_sampling is not None:
            dt_rng.setstate(checkpoint["dt_rng_state"])
        network.load_state_dict(checkpoint["network"])
        for optimizer, state in zip(optimizers, checkpoint["optimizers"], strict=True):
            optimizer.load_state_dict(state)
            for group in optimizer.param_groups:
                if torch.is_tensor(group["lr"]):
                    group["lr"] = group["lr"].to(device)
        for schedule, state in zip(schedules, checkpoint["schedulers"], strict=True):
            schedule.load_state_dict(state)
        del checkpoint
    args.output.mkdir(parents=True, exist_ok=True)
    if motion_windows is not None:
        (args.output / "motion-windows.json").write_text(json.dumps(motion_windows, indent=2) + "\n")
    (args.output / "data.json").write_text(json.dumps({
        "recipe": recipe, "seed": args.seed,
        "garments": [{"name": item.name, "vertices": len(item.rest), "faces": len(item.faces)}
                     for item in garments],
        "motions": {item.name: item.source for item in motions},
        "dt_sampling": dt_sampling,
        "execution": {name: getattr(args, name) for name in (
            "production", "device_step", "encoder_graph", "fused_layer_norm", "optimizer_graph", "contact_graph", "batch_contact_queries",
            "tf32", "triton", "triton_physics", "cute_contact", "cute_body",
            "bvh_width", "bvh_leaf_size", "cute_block_size",
        )},
    }, indent=2))
    geometry = TrainingGeometry(topology_transform, SkinningCache(device) if args.precompute_skinning else None,
                                args.bvh_leaf_size, args.bvh_width, args.cute_body, cute_energy, args.contact_graph)
    validation_geometry = None
    if args.validate_every:
        validation_geometry = TrainingGeometry(
            topology_transform, None, args.bvh_leaf_size, args.bvh_width, args.cute_body, cute_energy, False,
        )
    def make_training_instance(step):
        dt = None
        if dt_sampling is not None:
            slow, fast = RANDOM_DT_HZ
            dt = math.exp(dt_rng.uniform(math.log(1 / fast), math.log(1 / slow)))
        return make_instance(step, config, network, garments, motions, bodies, builders, rng, geometry, dt=dt)

    pool = [make_training_instance(start_step) for _ in range(args.pool_size)]
    contact_batch = ContactBatch() if args.batch_contact_queries else None
    metrics_path = args.output / "metrics.jsonl"
    with RunMonitor(args, asdict(config)) as monitor, metrics_path.open("w") as metrics:
        torch.cuda.synchronize(device)
        stretch_resets = 0
        started = time.perf_counter()
        for step in range(start_step, run_steps):
            pause_if_requested(torch.cuda.synchronize)
            if requested():
                raise SystemExit(75)
            for optimizer in optimizers:
                optimizer.zero_grad(set_to_none=True)
            measure = step == 0 or (step + 1) % args.log_every == 0 or step + 1 == run_steps
            scale = (1 / 300 + (1 - 1 / 300) * min(1., (step + 1) / 100000)
                     if args.contact_ramp else 1.)
            indices = rng.sample(range(len(pool)), args.batch_size)
            refreshes = [pool[i].refresh_needed for i in indices]
            selected = [pool[i] for i in indices]
            inputs, controls = zip(*(instance.iteration_inputs(
                refresh, compute_gradient=not args.triton_physics, contact_batch=contact_batch,
            ) for instance, refresh in zip(selected, refreshes)))
            if contact_batch is not None:
                contact_batch.flush()
            if args.triton_physics:
                for inputs_for_mesh, gradient in zip(
                    inputs, batch_gradient(selected, [instance.state.candidate for instance in selected],
                                           cute_contact=cute_contact, contact_scale=scale)
                ):
                    inputs_for_mesh["gradient"] = gradient[None]
            with network_matmul(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16):
                if packed:
                    updates = packed_updates(network, encode, inputs, graph_type=graph_type,
                                             feature_builder=feature_builder, head_norm=args.head_norm)
                else:
                    updates = [network_forward(**item) for item in inputs]
            proposals = [instance.proposal(control, update, history, measure and not cute_energy,
                                           compute_gradient=not args.triton_physics, contact_scale=scale)
                         for instance, control, (update, history) in zip(selected, controls, updates)]
            if args.triton_physics:
                results, _ = zip(*proposals)
                proposed_positions = [result.positions for result in results]
                energies = proposed_positions[0].new_zeros((len(results), 8)) if measure and cute_energy else None
                gradients_at_proposal = batch_gradient(selected, proposed_positions, cute_contact=cute_contact,
                                                      energies=energies, contact_scale=scale)
                if energies is not None:
                    results = [replace(result, energy=energy)
                               for result, energy in zip(results, energies.sum(1).unbind())]
                proposals = list(zip(results, gradients_at_proposal))
            optimization_submitted = False
            positions = [item[0].positions for item in proposals]
            if device_step is not None:
                gradients, status = device_step.prepare_backward(selected, proposals, measure)
                with network_matmul():
                    torch.autograd.backward(positions, gradients, retain_graph=True)
                parameter_gradients = [p.grad for p in network.parameters() if p.grad is not None]
                overflow.zero_()
                torch._amp_foreach_non_finite_check_and_unscale_(parameter_gradients, overflow, identity)
                device_step.stage_status(status, overflow)
                if (conditional_optimizer and optimizer_graph.gated
                        and len(parameter_gradients) == len(optimizer_graph.parameters)):
                    optimizer_graph.step(device_step.permit)
                    optimization_submitted = True
                *decisions, nonfinite = device_step.read_status()
                valid = [bool(code & 1) for code in decisions]
                count = sum(valid)
                if 0 < count < len(selected):
                    optimization_submitted = False
                    # Omitting invalid autograd branches avoids propagating 0 * NaN.
                    for optimizer in optimizers:
                        optimizer.zero_grad(set_to_none=True)
                    normalized, _ = normalize_proposal_gradients(proposals, measure)
                    usable = [position for position, ok in zip(positions, valid) if ok]
                    corrected = torch._foreach_div(
                        [gradient for gradient, ok in zip(normalized, valid) if ok], count)
                    with network_matmul():
                        torch.autograd.backward(usable, corrected)
                    parameter_gradients = [p.grad for p in network.parameters() if p.grad is not None]
                    overflow.zero_()
                    torch._amp_foreach_non_finite_check_and_unscale_(parameter_gradients, overflow, identity)
                    nonfinite = bool(overflow)
            else:
                normalize = normalize_proposal_gradients if args.triton else normalize_proposals
                normalized, validity = normalize(proposals, measure)
                refresh_gpu = torch.stack([instance.needs_refresh(position.detach())
                                           for instance, position in zip(selected, positions)])
                valid, refresh_next = torch.stack((validity, refresh_gpu)).tolist()
                count = sum(valid)
                if count:
                    usable = [position for position, ok in zip(positions, valid) if ok]
                    gradients = torch._foreach_div(
                        [gradient for gradient, ok in zip(normalized, valid) if ok], count)
                    with network_matmul():
                        torch.autograd.backward(usable, gradients)
                    if args.triton:
                        parameter_gradients = [p.grad for p in network.parameters() if p.grad is not None]
                        overflow.zero_()
                        torch._amp_foreach_non_finite_check_and_unscale_(parameter_gradients, overflow, identity)
                        nonfinite = bool(overflow)
                    else:
                        checks = [torch.isfinite(p.grad).all() for p in network.parameters() if p.grad is not None]
                        nonfinite = not torch.stack(checks).all()
            if not count:
                raise RuntimeError(f"All sampled instances became unstable at step {step + 1}")
            if nonfinite:
                raise RuntimeError(f"Nonfinite network gradients at step {step + 1}")
            replacements = []
            if args.stretch_reset:
                with torch.no_grad():
                    finished = [j for j, inst in enumerate(selected)
                                if valid[j] and inst.state.iteration + 1 == inst.solver.config.iterations
                                and inst.state.frame + 1 < inst.horizon]
                    if finished:
                        failed = torch.stack([(selected[j].solver.model.edge_ratios(positions[j]) > 4.)
                                              .float().mean() > .05 for j in finished]).tolist()
                        for j, bad in zip(finished, failed):
                            if bad:
                                stretch_resets += 1
                                replacements.append(indices[j])
            for slot, (i, (result, _), ok) in enumerate(zip(indices, proposals, valid)):
                if i in replacements:
                    continue
                instance = pool[i]
                state, solver = instance.state, instance.solver
                if device_step is not None:
                    code = decisions[slot]
                    if code & 8:
                        replacements.append(i)
                        continue
                    solver.accept(state, result)
                    if code & 2:
                        solver.finish(state, velocity=state.velocity)
                    instance.refresh_needed = bool(code & 4)
                else:
                    if ok:
                        instance.refresh_needed = refresh_next[slot]
                        solver.accept(state, result)
                        if state.iteration == solver.config.iterations:
                            solver.finish(state)
                            instance.refresh_needed = False
                    if not ok or state.frame == instance.horizon:
                        replacements.append(i)
            if not optimization_submitted:
                if optimizer_graph is None:
                    for optimizer in optimizers:
                        optimizer.step()
                elif conditional_optimizer and optimizer_graph.steps == 3:
                    if count == len(selected):
                        optimizer_graph.step(device_step.permit)
                    else:
                        optimizer_graph.step_eager()
                else:
                    optimizer_graph.step()
            for schedule in schedules:
                schedule.step()
            for i in replacements:
                pool[i] = make_training_instance(step)
            if measure:
                energies = [item[0].energy for item, ok in zip(proposals, valid) if ok]
                mean_energy = torch.stack(energies).mean().item()
                elapsed = time.perf_counter() - started
                line = json.dumps({"step": step + 1, "energy": mean_energy,
                                   "contact_scale": scale, "stretch_resets": stretch_resets,
                                   "valid_instances": count, "lr": float(schedules[0].get_last_lr()[0]),
                                   "elapsed_seconds": elapsed, "steps_per_second": (step + 1 - start_step) / elapsed,
                                   **({"dt_min": min(i.solver.model.config.dt for i in selected),
                                       "dt_max": max(i.solver.model.config.dt for i in selected)}
                                      if dt_sampling is not None else {}),
                                   **({"encoder_graph_buckets": len(encoder_graph.buckets),
                                       "encoder_graph_replays": encoder_graph.replays}
                                      if encoder_graph is not None else {}),
                                   **({"device_step_graph_replays": device_step.replays}
                                      if device_step is not None else {})})
                print(line, flush=True)
                metrics.write(line + "\n")
                metrics.flush()
                monitor.log({f"train/{name}": value for name, value in json.loads(line).items()})
            if (step + 1) % args.save_every == 0 or step + 1 == run_steps:
                temporary = args.output / "checkpoint.tmp"
                torch.save({"step": step + 1, "recipe": recipe, "network": network.state_dict(),
                            "config": asdict(config), "dt_sampling": dt_sampling,
                            **({"dt_rng_state": dt_rng.getstate()} if dt_sampling is not None else {}),
                            "optimizers": [opt.state_dict() for opt in optimizers],
                            "schedulers": [schedule.state_dict() for schedule in schedules]}, temporary)
                temporary.replace(args.output / "checkpoint.pt")
                checkpoint = monitor.checkpoint(step + 1)
                if args.validate_every and (
                    step + 1 == args.save_every or (step + 1) % args.validate_every == 0
                    or step + 1 == run_steps
                ):
                    results = {}
                    for hz in VALIDATION_DT_HZ if dt_sampling is not None else (None,):
                        validation_rng = random.Random(args.seed + 83171)
                        values = validate_checkpoint(
                            checkpoint, network, lambda evaluator: make_instance(
                                10000, config, evaluator, garments, motions, bodies, builders,
                                validation_rng, validation_geometry,
                                dt=1 / hz if hz is not None else None,
                                validation_horizon=round(VALIDATION_SECONDS * hz) if hz is not None else None,
                            ),
                            track_stretch=True,
                        )
                        prefix = f"{hz}hz/" if hz is not None else ""
                        results.update({prefix + name: value for name, value in values.items()})
                    monitor.validation(step + 1, checkpoint, results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--garments", type=Path, default=Path("training/garments.txt"))
    parser.add_argument("--data", type=Path, default=Path(".cache/data"))
    parser.add_argument("--amass", type=Path, help="Optional AMASS CMU directory")
    parser.add_argument("--motion-windows", type=Path, help="Manifest of AMASS frame windows aligned to VTO")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--random-dt", action="store_true",
                        help="Sample per-instance dt log-uniformly from 1/480 to 1/30 seconds")
    parser.add_argument("--steps", type=int, default=500_000)
    parser.add_argument("--stop-after", type=int, help="Stop early without shortening the LR schedule")
    parser.add_argument("--pool-size", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit-memory", action="store_true", help="Cap CUDA allocator at 16 GiB")
    parser.add_argument("--head-norm", action="store_true")
    parser.add_argument("--official-optim", action="store_true")
    parser.add_argument("--contact-ramp", action="store_true")
    parser.add_argument("--stretch-reset", action="store_true")
    parser.add_argument("--production", action="store_true", help="Use the optimized training preset")
    parser.add_argument("--device-step", action=argparse.BooleanOptionalAction,
                        help="Compute proposal decisions and frame integration on CUDA")
    parser.add_argument("--batch-contact-queries", action=argparse.BooleanOptionalAction,
                        help="Collect independent dynamic collision lists together")
    parser.add_argument("--contact-graph", action=argparse.BooleanOptionalAction,
                        help="Capture the training collision grid query")
    parser.add_argument("--encoder-graph", action=argparse.BooleanOptionalAction,
                        help="Capture packed encoder forward and backward in CUDA Graphs")
    parser.add_argument("--fused-layer-norm", action=argparse.BooleanOptionalAction,
                        help="Fuse FP32 LayerNorm backward reductions with Triton")
    parser.add_argument("--packed", action="store_true", help="Run sampled meshes as a disjoint graph batch")
    parser.add_argument("--precompute-skinning", action="store_true", help="Cache SMPL affine joint data and skinning CUDA graphs")
    parser.add_argument("--resident-motion", action="store_true", help="Keep motion assets in VRAM and interpolate on the GPU")
    parser.add_argument("--bvh-width", type=int, choices=(2, 4, 8), help="Child fanout for the CuTe LBVH")
    parser.add_argument("--bvh-leaf-size", type=int, choices=(4, 8), help="Triangles per leaf in the CUDA LBVH")
    parser.add_argument("--cute-body", action="store_true", help="Use CuTe DSL for body LBVH queries")
    parser.add_argument("--cute-block-size", type=int, choices=(64, 128, 256))
    parser.add_argument("--cute-contact", action="store_true", help="Batch vertex–triangle and edge–edge contacts using CuTe DSL")
    parser.add_argument("--triton-physics", action="store_true", help="Batch base cloth physics gradients with Triton")
    parser.add_argument("--triton", action="store_true", help="Use packed graphs with Triton neighborhood aggregation")
    parser.add_argument("--jax", action="store_true", help="Use a JAX encoder for packed graphs (requires CUDA JAX)")
    parser.add_argument("--cugraph-pyg", action="store_true", help="Use cuGraph-PyG storage and PyG sparse aggregation")
    parser.add_argument("--compile", action="store_true", help="Compile the neural forward and backward with PyTorch Inductor")
    parser.add_argument("--optimizer-graph", action="store_true", help="Capture and replay the optimizer updates")
    parser.add_argument("--batched-muon", action="store_true", help="Batch equal-shaped Muon matrix updates")
    parser.add_argument("--tf32", action="store_true", help="Allow TF32 Tensor Cores in network forward and backward")
    parser.add_argument("--bf16", action="store_true", help="Use BF16 autocast for the network")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=5000)
    parser.add_argument("--resume-checkpoint", type=Path,
                        help="Restore model, optimizer and schedule; rebuild the sampled instance pool")
    parser.add_argument("--keep-checkpoints", action="store_true",
                        help="Keep immutable copies of numbered checkpoints")
    parser.add_argument("--validate-every", type=int, default=0,
                        help="Validate the first, final, and periodic saved checkpoints")
    parser.add_argument("--wandb-project")
    parser.add_argument("--wandb-entity")
    parser.add_argument("--wandb-run-id", help="Resume this existing W&B run")
    args = parser.parse_args()
    if args.production:
        args.triton = args.triton_physics = args.batched_muon = args.optimizer_graph = True
        args.resident_motion = args.precompute_skinning = args.cute_contact = args.tf32 = True
        if args.bvh_leaf_size is None:
            args.bvh_leaf_size = 4
    if any((args.head_norm, args.contact_ramp, args.stretch_reset)) and not args.production:
        parser.error("Cubic training ablations require --production")
    if args.cute_block_size is None:
        args.cute_block_size = 64 if args.production else 128
    if args.bvh_width is None:
        args.bvh_width = 4 if args.production and args.cute_body else 2
    if args.device_step is None:
        args.device_step = args.production
    if args.contact_graph is None:
        args.contact_graph = args.production and args.device_step
    if args.batch_contact_queries is None:
        args.batch_contact_queries = args.production and args.device_step
    if args.batch_contact_queries and not args.triton_physics:
        parser.error("--batch-contact-queries requires --triton-physics")
    if args.device_step and not args.triton:
        parser.error("--device-step requires --triton")
    if args.encoder_graph is None:
        args.encoder_graph = args.production
    if args.fused_layer_norm is None:
        args.fused_layer_norm = args.production
    if args.encoder_graph and (not args.triton or args.compile or args.bf16 or args.jax or args.cugraph_pyg):
        parser.error("--encoder-graph requires the eager FP32 Triton encoder")
    if args.fused_layer_norm and (args.compile or args.bf16 or args.jax):
        parser.error("--fused-layer-norm requires the eager FP32 network")
    if not 1 <= args.batch_size <= args.pool_size:
        parser.error("Require 1 <= batch size <= pool size")
    if min(args.steps, args.log_every, args.save_every) < 1:
        parser.error("Steps and logging/checkpoint intervals must be positive")
    if args.validate_every < 0 or args.validate_every % args.save_every:
        parser.error("--validate-every must be zero or a positive multiple of --save-every")
    if args.stop_after is not None and not 1 <= args.stop_after <= args.steps:
        parser.error("--stop-after must be between 1 and --steps")
    if args.tf32 and (args.bf16 or args.jax or args.compile):
        parser.error("--tf32 requires the eager FP32 network")
    if args.jax and (args.compile or args.triton or args.bf16):
        parser.error("--jax uses its own FP32 compiled encoder")
    if args.bvh_width != 2 and not args.cute_body:
        parser.error("--bvh-width applies to --cute-body")
    if args.cute_body and not args.triton_physics:
        parser.error("--cute-body requires --triton-physics")
    if args.cute_contact and not args.triton_physics:
        parser.error("--cute-contact requires --triton-physics")
    if args.optimizer_graph and not args.batched_muon:
        parser.error("--optimizer-graph requires --batched-muon")
    if args.cugraph_pyg:
        if args.jax or args.triton or args.compile or args.bf16:
            parser.error("--cugraph-pyg uses its own FP32 sparse aggregation")
        from training.pyg_graph import graph_storage, store_topology

        with graph_storage():
            train(args, topology_transform=store_topology)
    else:
        train(args)


if __name__ == "__main__":
    main()
