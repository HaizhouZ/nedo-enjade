"""Train on independently sampled cloth states using enjade proposal gradients."""

import json
import math
import time

import torch
from enjade.common import runtime as gpu

from nedo.state import History
from training.enjade_contact_scratch import ContactScratch
from training.enjade_domain import PhysicsSampler, RANGES
from training.smcg_step import smcg_step

REFERENCE_DT = 1 / 120
VALIDATION_HZ = (480, 240, 120, 60, 30)


class ClothStates:
    """Sample nearby sheets, tilted patches, and separated sheets at fixed topology."""

    def __init__(self, owners, *, half_thickness=None, randomized_margin=None):
        self.positions = [torch.from_dlpack(owner.integration.positions).view(-1, 3) for owner in owners]
        self.velocities = [torch.from_dlpack(owner.integration.velocity).view(-1, 3) for owner in owners]
        self.candidates = [torch.from_dlpack(owner.integration.trial).view(-1, 3) for owner in owners]
        self.timesteps = [torch.from_dlpack(owner.integration.scalars)[0, owner.plane.dt_offset]
                          for owner in owners]
        self.rest = torch.stack(self.positions)
        self.device = self.rest.device
        self.batch, n, _ = self.rest.shape
        self.xy = self.rest[..., :2].reshape(self.batch, 2, n // 2, 2)
        self.centered = self.xy - self.xy.mean(dim=2, keepdim=True)
        self.contact_scratch = ContactScratch(owners)
        self.half_thickness = half_thickness
        self.physics = None if randomized_margin is None else PhysicsSampler(owners, randomized_margin)
        self.parameters = None

    def sample(self, rng):
        def uniform(*shape):
            return torch.rand(shape, generator=rng, device=self.device)

        x, y = self.centered.unbind(-1)
        shared_shape = 0.00025 * torch.sin(35 * x + 25 * y + 2 * math.pi * uniform(self.batch, 1, 1))
        tilt = 0.0015 * (uniform(self.batch, 1, 1) - 0.5) * (x / 0.24)
        near = uniform(self.batch, 1) < 0.75
        bottom = torch.where(near, 0.0011 + 0.0007 * uniform(self.batch, 1),
                             0.004 + 0.012 * uniform(self.batch, 1))
        separation = torch.where(near, 0.00105 + 0.0009 * uniform(self.batch, 1),
                                 0.004 + 0.009 * uniform(self.batch, 1))
        heights = torch.stack((bottom, bottom + separation), dim=1)
        q = self.rest.clone().view(self.batch, 2, -1, 3)
        q[..., :2] += 0.004 * (uniform(self.batch, 2, 1, 2) - 0.5)
        q[..., 2] = heights + shared_shape + tilt
        if self.half_thickness is not None:
            lower, upper = q[:, 0, :, 2], q[:, 1, :, 2]
            lower.add_((self.half_thickness + 1e-5 - lower.amin(dim=1, keepdim=True)).clamp_min(0))
            upper.add_((lower.amax(dim=1, keepdim=True) + 2 * self.half_thickness + 1e-5
                        - upper.amin(dim=1, keepdim=True)).clamp_min(0))
        velocity = 0.04 * (uniform(self.batch, 2, 1, 3) - 0.5)
        return q.flatten(1, 2), velocity.expand_as(q).flatten(1, 2).contiguous()

    def assemble(self, rng, native_stage, prepare, *, fixed_hz=None):
        positions, velocities = self.sample(rng)
        if fixed_hz is None:
            # Uniform in log2(dt), with endpoints at four times either side of 1/120 s.
            context = 2 * torch.rand((self.batch,), generator=rng, device=self.device) - 1
            dt = REFERENCE_DT * torch.exp2(2 * context)
        else:
            dt = torch.full((self.batch,), 1 / fixed_hz, device=self.device)
            context = torch.full_like(dt, math.log2(120 / fixed_hz) / 2)
        torch._foreach_copy_(self.positions, list(positions.unbind(0)))
        torch._foreach_copy_(self.velocities, list(velocities.unbind(0)))
        torch._foreach_copy_(self.timesteps, list(dt.unbind(0)))
        if self.physics is not None:
            self.parameters = self.physics.sample(rng)

        self.run_with_cold_contacts(native_stage, prepare, new_batch=True)
        return context[:, None, None].expand(-1, positions.shape[1], 1)

    def run_with_cold_contacts(self, native_stage, evaluate, *, new_batch=False):
        def prepare_sample(owner):
            self.contact_scratch.reset(owner, new_batch=new_batch)
            evaluate(owner)

        native_stage(prepare_sample)

    def evaluate(self, positions, native_stage, evaluate):
        torch._foreach_copy_(self.candidates, list(positions.unbind(0)))
        self.run_with_cold_contacts(native_stage, evaluate)


def train(args, owners, native_stage, physical, network, optimizers, network_config,
          graph, pinned, rhs, statuses, resume, *, pcg_reference=None):
    dual = args.native_dual_state
    smcg = args.step_rule == "smcg"
    randomized_margin = args.contact_margin if args.randomize_physics else None
    states = ClothStates(owners, half_thickness=physical.collision_half_thickness(owners) if dual else None,
                         randomized_margin=randomized_margin)
    initial = network.initial_history(states.rest)
    forward = network
    choose_step = smcg_step
    if args.compile_network:
        # Capture the full correction outside Inductor, together with enjade and Muon.
        options = {"triton.cudagraphs": False}
        if args.inductor_gemm_backends:
            options.update(max_autotune_gemm=True, max_autotune_gemm_backends=args.inductor_gemm_backends)
        forward = torch.compile(network, backend="inductor", fullgraph=True, dynamic=False, options=options)
        if smcg:
            choose_step = torch.compile(smcg_step, backend="inductor", fullgraph=True, dynamic=False,
                                        options={"triton.cudagraphs": False})
    training_rng = torch.Generator(device=states.device).manual_seed(args.seed)
    validation_seed = (args.seed + 0x729DAB45) % (1 << 64)
    config = {"network": network_config, "seed": args.seed, "resolution": args.resolution,
              "batch_size": states.batch,
              "contact_margin": args.contact_margin, "cache_slack": args.cache_slack,
              "cache_capacity": args.cache_capacity, "optimized_network": args.optimized_network,
              "dataset": "procedural_double_sheet_v1",
              "optimizers": ["batched_muon", "adamw"],
              "objective": "enjade_force_at_proposal",
              "same_frame_iterations": args.same_frame_iterations,
              "dt": {"distribution": "log_uniform", "min": 1 / 480, "max": 1 / 30,
                     "conditioning_reference": REFERENCE_DT}}
    if dual:
        config.update({"dataset": "procedural_double_sheet_clearance_v1",
                       "objective": "enjade_native_dual_trial_force"})
    if smcg:
        config["step_rule"] = "smcg_damped_bfgs_active_energy"
    if args.randomize_physics:
        config["physics_sampling"] = {name: list(bounds) for name, bounds in RANGES.items()}
    start_step = 0
    if resume is not None:
        saved_config = {"batch_size": 8, **resume["config"]}
        if saved_config != config:
            raise ValueError("Resume requires the same training configuration")
        for optimizer, state in zip(optimizers, resume["optimizers"], strict=True):
            optimizer.load_state_dict(state)
        training_rng.set_state(resume["sampler_rng"])
        start_step = resume["step"]
        if start_step >= args.frames:
            raise ValueError("--updates must exceed the checkpoint step")

    args.output.mkdir(parents=True, exist_ok=True)
    if resume is None and ((args.output / "checkpoint.pt").exists() or (args.output / "metrics.jsonl").exists()):
        raise FileExistsError("Training output already exists; use --resume or choose a new output directory")
    run = None
    if args.wandb_project:
        import wandb

        run_id = None if resume is None else resume.get("wandb_run_id")
        run = wandb.init(project=args.wandb_project, config=config, id=run_id,
                         resume="allow" if run_id else None)

    run_start = time.perf_counter()

    def publish(step, metrics):
        metrics = {
            "progress/completed_updates": step,
            "progress/total_updates": args.frames,
            "progress/percent": 100 * step / args.frames,
            "progress/elapsed_s": time.perf_counter() - run_start,
            **metrics,
        }
        row = {"step": step, **metrics}
        with (args.output / "metrics.jsonl").open("a") as log:
            log.write(json.dumps(row, allow_nan=False) + "\n")
        print(json.dumps(row, allow_nan=False), flush=True)
        if run is not None:
            run.log(metrics, step=step)

    current = torch.empty_like(states.rest)
    right = torch.empty_like(current)
    history = network.initial_history(current)
    trial_step = torch.zeros_like(current)
    context = current.new_empty((states.batch, current.shape[1], 1))
    initial_scale = current.new_empty((states.batch, 1, 1))
    active = torch.empty((states.batch,), dtype=torch.bool, device=states.device)
    cache_valid = [torch.from_dlpack(owner.dat.search_builder.pages.control)[0, 2] for owner in owners]

    def invalid_worlds():
        contact = torch.stack(statuses[:states.batch]).flatten(1).ne(0).any(dim=1)
        local = torch.stack(statuses[states.batch:]).flatten(1).ne(0).any(dim=1)
        return contact | local

    def begin(rng, *, fixed_hz=None):
        context.copy_(states.assemble(rng, native_stage, physical.prepare, fixed_hz=fixed_hz))
        current.copy_(torch.stack(states.candidates))
        force = torch.stack(rhs)
        active.copy_(~invalid_worlds() & torch.isfinite(force).flatten(1).all(dim=1))
        right.copy_(torch.where(active[:, None, None], force, 0))
        history.last_gradient.copy_(initial.last_gradient)
        history.last_update.copy_(initial.last_update)
        if not smcg:
            history.log_scale.copy_(initial.log_scale)
        if smcg:
            trial_step.zero_()
        initial_scale.copy_(right.square().mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-6))

    def correction(*, train_weights):
        curvature = torch.stack(physical.energy_diagonals) if smcg else None
        proposal, next_history = forward(gradient=-right, history=history, pinned=pinned,
                                         graph=graph, node_context=context, local_curvature=curvature)
        if smcg:
            proposal = choose_step(proposal, -right, history.last_gradient, trial_step, curvature)
        with torch.no_grad():
            candidate = current + proposal.detach()
            finite_candidate = torch.isfinite(candidate).flatten(1).all(dim=1)
            eligible = active & finite_candidate
            if dual:
                candidate, displacement = physical.step(torch.where(eligible[:, None, None], proposal.detach(), 0),
                                                        eligible, native_stage)
            else:
                states.evaluate(torch.where(eligible[:, None, None], candidate, current),
                                native_stage, physical.evaluate_candidate)
                displacement = candidate - current
            final_force = torch.stack(rhs)
            failed = invalid_worlds() | ~torch.isfinite(final_force).flatten(1).all(dim=1)
            accepted = eligible & ~failed
            keep = accepted[:, None, None]
            if dual:
                # Native recovery may already have changed its history on failure.
                # Retire that world until fresh state is sampled at the next timestep.
                active.logical_and_(~(eligible & failed))
            # The next candidate can safely reuse coverage only from a valid search.
            for flag, valid_search in zip(cache_valid, (~failed).unbind(), strict=True):
                flag.mul_(valid_search)
            scale = right.square().mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-6)
            gradient = torch.where(keep, -final_force / scale, 0)
            directional = torch.where(keep, -proposal.detach() * right / scale, 0).mean()
        if train_weights:
            muon, adamw = optimizers
            for optimizer in optimizers:
                optimizer.zero_grad(set_to_none=True)
            proposal.backward(gradient / proposal.numel())
            has_valid = accepted.any()
            muon.step(enabled=has_valid)
            adamw.found_inf = (~has_valid).float()
            adamw.step()
            del adamw.found_inf
        with torch.no_grad():
            # Inductor may save history views for backward. Publish the next
            # correction's input buffers only after the backward has consumed them.
            history.last_gradient.copy_(torch.where(keep, next_history.last_gradient, history.last_gradient))
            history.last_update.copy_(torch.where(keep, displacement, history.last_update))
            if smcg:
                trial_step.copy_(torch.where(keep, candidate - current, trial_step))
            else:
                history.log_scale.copy_(torch.where(keep, next_history.log_scale.detach(), history.log_scale))
            current.copy_(torch.where(keep, candidate, current))
            right.copy_(torch.where(keep, final_force, right))
            residual = torch.where(active, (right / initial_scale).square().mean(dim=(1, 2)), 0)
            residual = (residual.sum() / active.sum().clamp_min(1)).sqrt()
            stats = torch.stack((directional, residual, (~accepted).float().mean()))
        return stats

    def compare_pcg(rng, learned_anchor):
        # Native BSR's inertia coefficient is bound at the reference simulation's dt.
        # A fresh solver also keeps the symbolic matrix and contact history independent.
        seed_state = rng.get_state()
        learned_valid = active.clone()
        learned_residual = (right / initial_scale).square().mean(dim=(1, 2))

        def launch_reference():
            reference, backend = pcg_reference()
            owners = reference._solvers
            sampled = ClothStates(owners, half_thickness=states.half_thickness, randomized_margin=randomized_margin)

            def stage(callback):
                for owner in owners:
                    callback(owner)

            flags = [torch.from_dlpack(owner.integration.status)[0, 2] for owner in owners]
            diagnostics = [torch.from_dlpack(owner.assembly.data.diagnostic).flatten() for owner in owners]
            node_context = sampled.assemble(rng, stage, backend.prepare_pcg, fixed_hz=120)
            return reference, backend, stage, flags, diagnostics, node_context

        def valid_force(force, flags, diagnostics):
            return (~torch.stack(flags).ne(0)
                    & ~torch.stack(diagnostics).ne(0).any(dim=1)
                    & torch.isfinite(force).flatten(1).all(dim=1))

        def world_mean(values, valid):
            return torch.where(valid, values, 0).sum() / valid.sum().clamp_min(1)

        def reference_metrics():
            reference, backend, stage, flags, diagnostics, _ = launch_reference()
            initial_force = torch.stack(backend.baseline_rhs)
            scale = initial_force.square().mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-6)
            for _ in range(5):
                stage(backend.pcg_outer)
            force = torch.stack(backend.baseline_rhs)
            valid = valid_force(force, flags, diagnostics)
            matched = valid & learned_valid
            values = {
                "val/pcg/120hz_relative_residual": world_mean(
                    (force / scale).square().mean(dim=(1, 2)), valid).sqrt(),
                "val/pcg/120hz_valid_fraction": valid.float().mean(),
                "val/pcg/120hz_matched_fraction": matched.float().mean(),
                "val/pcg/120hz_nedo_matched_residual": world_mean(learned_residual, matched).sqrt(),
                "val/pcg/120hz_anchor_rms_difference_m": world_mean(
                    (learned_anchor - torch.stack(backend.anchors)).square().mean(dim=(1, 2)), matched).sqrt(),
                "val/pcg/120hz_local_diagnostic_fraction": torch.stack(diagnostics).ne(0).any(dim=1).float().mean(),
            }
            status = torch.stack(flags)
            for bit in (1, 2, 4, 16, 32):
                values[f"val/pcg/120hz_status_bit_{bit}_fraction"] = (status & bit).ne(0).float().mean()
            return {key: value.item() for key, value in values.items()}

        def warmstart_metrics():
            rng.set_state(seed_state)
            reference, backend, stage, flags, diagnostics, node_context = launch_reference()
            previous_anchor = torch.stack(backend.anchors)
            previous_trial = torch.stack(backend.trials)
            initial_force = torch.stack(backend.baseline_rhs)
            scale = initial_force.square().mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-6)
            stage(backend.pcg_outer)
            initial_valid = valid_force(torch.stack(backend.baseline_rhs), flags, diagnostics)
            actual_update = torch.stack(backend.anchors) - previous_anchor
            force = torch.stack(backend.baseline_rhs)
            scale_history = (initial.log_scale if smcg else
                             actual_update.abs().amax(dim=1, keepdim=True).clamp_min(1e-8).log())
            node_history = History(-initial_force, actual_update, scale_history)
            curvature = torch.stack(backend.baseline_curvature) if smcg else None
            proposal, _ = forward(gradient=-force, history=node_history, pinned=pinned,
                                  graph=graph, node_context=node_context, local_curvature=curvature)
            if smcg:
                proposal = choose_step(proposal, -force, node_history.last_gradient,
                                       torch.stack(backend.trials) - previous_trial,
                                       curvature)
            # Only the independent PCG run uses the line search.
            for owner in reference._solvers:
                owner.linesearch = None
            eligible = initial_valid & torch.isfinite(proposal).flatten(1).all(dim=1)
            backend.step(torch.where(eligible[:, None, None], proposal, 0), eligible, stage)
            final_force = torch.stack(tuple(backend.outputs.values()))
            matched = eligible & valid_force(final_force, flags, diagnostics)
            values = {
                "val/pcg_warmstart/120hz_compared_fraction": matched.float().mean(),
                "val/pcg_warmstart/120hz_before_nedo_matched_residual": world_mean(
                    (force / scale).square().mean(dim=(1, 2)), matched).sqrt(),
                "val/pcg_warmstart/120hz_after_nedo_matched_residual": world_mean(
                    (final_force / scale).square().mean(dim=(1, 2)), matched).sqrt(),
                "val/pcg_warmstart/120hz_history_displacement_rms_m": world_mean(
                    actual_update.square().mean(dim=(1, 2)), matched).sqrt(),
            }
            return {key: value.item() for key, value in values.items()}

        return reference_metrics() | warmstart_metrics()

    @torch.no_grad()
    def validate():
        network.eval()
        results = {}
        summaries = []
        try:
            for hz in VALIDATION_HZ:
                rng = torch.Generator(device=states.device).manual_seed(validation_seed)
                values = []
                pcg_values = []
                for _ in range(args.validation_batches):
                    sample_rng = rng.get_state() if dual and args.pcg_baseline and hz == 120 else None
                    begin(rng, fixed_hz=hz)
                    values.append(torch.stack([correction(train_weights=False)
                                               for _ in range(args.same_frame_iterations)]))
                    if sample_rng is not None:
                        reference_rng = torch.Generator(device=states.device)
                        reference_rng.set_state(sample_rng)
                        comparison = compare_pcg(reference_rng, torch.stack(physical.anchors))
                        pcg_values.append(comparison)
                if pcg_values:
                    for key in pcg_values[0]:
                        results[key] = sum(value[key] for value in pcg_values) / len(pcg_values)
                summary = torch.stack(values).mean(dim=0)
                summaries.append(summary)
                for label, offset in (("first", 0), ("last", -1)):
                    directional, residual, skipped = summary[offset].tolist()
                    results[f"val/{label}/{hz}hz_directional_derivative"] = directional
                    results[f"val/{label}/{hz}hz_relative_residual"] = residual
                    results[f"val/{label}/{hz}hz_skipped_fraction"] = skipped
            mean = torch.stack(summaries).mean(dim=0)
            for label, offset in (("first", 0), ("last", -1)):
                directional, residual, skipped = mean[offset].tolist()
                results[f"val/{label}/directional_derivative"] = directional
                results[f"val/{label}/relative_residual"] = residual
                results[f"val/{label}/skipped_fraction"] = skipped
            return results
        finally:
            network.train()

    def checkpoint(step):
        if not all(torch.isfinite(parameter).all().item() for parameter in network.parameters()):
            raise RuntimeError(f"Nonfinite parameters at step {step}")
        pending = args.output / "checkpoint.tmp"
        torch.save({"config": config, "network": network.state_dict(),
                    "optimizers": [optimizer.state_dict() for optimizer in optimizers],
                    "sampler_rng": training_rng.get_state(), "step": step,
                    "wandb_run_id": None if run is None else run.id}, pending)
        pending.replace(args.output / "checkpoint.pt")

    try:
        if start_step == 0:
            publish(0, validate())
        window_start = time.perf_counter()
        window_step = start_step
        captured = None
        iterations = args.same_frame_iterations
        skipped = current.new_zeros(())
        for previous_step in range(start_step, args.frames, iterations):
            count = min(iterations, args.frames - previous_step)
            step = previous_step + count
            begin(training_rng)
            for offset in range(count):
                if args.cuda_graph and previous_step + offset >= start_step + 3:
                    if captured is None:
                        captured = torch.cuda.CUDAGraph()
                        stream = torch.cuda.Stream()
                        with (gpu._suspend_capture_gc(), torch.cuda.graph(captured, stream=stream),
                              gpu.stream(gpu.Stream(handle=stream.cuda_stream))):
                            graph_metrics = correction(train_weights=True)
                    captured.replay()
                    metrics = graph_metrics
                else:
                    metrics = correction(train_weights=True)
                skipped.add_(metrics[2])
            due_validation = previous_step // args.validate_every != step // args.validate_every or step == args.frames
            due_log = previous_step // args.log_every != step // args.log_every
            if due_log or due_validation:
                torch.cuda.synchronize()
                rate = (step - window_step) / (time.perf_counter() - window_start)
                directional, residual, _ = metrics.tolist()
                skipped_fraction = skipped.item() / (step - window_step)
                skipped.zero_()
                progress = {"train/last_directional_derivative": directional,
                            "train/last_relative_residual": residual, "train/skipped_fraction": skipped_fraction,
                            "train/updates_per_s": rate}
                if window_step != start_step or not args.compile_network:
                    progress["progress/remaining_train_s"] = (args.frames - step) / rate
                if states.parameters is not None:
                    for name, bounds in zip(RANGES, torch.stack((states.parameters.amin(dim=0),
                                                                states.parameters.amax(dim=0))).T.tolist(), strict=True):
                        factor = args.contact_margin if name == "margin_scale" else 1
                        label = "margin_m" if name == "margin_scale" else name
                        progress[f"sample/{label}_min"] = factor * bounds[0]
                        progress[f"sample/{label}_max"] = factor * bounds[1]
                if due_validation:
                    progress.update(validate())
                publish(step, progress)
                window_step, window_start = step, time.perf_counter()
            if previous_step // args.checkpoint_every != step // args.checkpoint_every or step == args.frames:
                checkpoint_start = time.perf_counter()
                checkpoint(step)
                window_start += time.perf_counter() - checkpoint_start
    finally:
        if run is not None:
            run.finish()
