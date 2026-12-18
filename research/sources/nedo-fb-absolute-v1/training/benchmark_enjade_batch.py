"""Measure synchronous batch-8 updates through enjade's native contact path."""
import argparse
import json
import math
from pathlib import Path
import time

import torch

from nedo.nn.network import LearnedOptimizer
from nedo.state import History
from training.enjade_matrix import apply_cloth_matrix_views, cloth_matrix_views
from training.triton_graph import SymmetricTritonGraph
from training.triton_layer_norm import fuse_layer_norms


def main(*, direct_cloth_training=False, native_dual_default=False):
    description = "Train NeDO with enjade FB contact and direct learned cloth updates." if direct_cloth_training else __doc__
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--weights", type=Path,
                        help="Explicit checkpoint for warm-start or compatibility experiments")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates" if direct_cloth_training else "--frames", dest="frames", type=int, default=12)
    parser.set_defaults(warmup=0, close_contact=False, update_graph=False, frame_graph=False)
    parser.add_argument("--serial", action="store_true", help="Submit native stages on a single stream")
    parser.add_argument("--optimized-network", action="store_true",
                        help="Use TF32 network matmuls and fused FP32 LayerNorm backward")
    if not direct_cloth_training:
        parser.add_argument("--warmup", type=int, default=8)
        parser.add_argument("--close-contact", action="store_true")
        parser.add_argument("--update-graph", action="store_true", help="Capture the PyTorch update")
        parser.add_argument("--frame-graph", action="store_true", help="Capture native stages and updates together")
        parser.add_argument("--native-linesearch", action="store_true",
                            help="Enable enjade's trial step length selection")
    parser.set_defaults(native_linesearch=False)
    if not direct_cloth_training:
        parser.add_argument("--stop-on-native-error", action="store_true",
                            help="Synchronize each frame and report the first failing native status")
    parser.add_argument("--cache-capacity", type=int, default=1048576)
    parser.add_argument("--cache-slack", type=float, help="Override enjade's search cache slack in metres")
    parser.add_argument("--contact-margin", type=float, default=0.0005,
                        help="Surface margin before shell thickness is added, in metres")
    if not direct_cloth_training:
        parser.add_argument("--max-step", type=float, default=0.005,
                            help="Fixed cap on the largest learned displacement component, in metres")
    else:
        parser.set_defaults(max_step=None)
    parser.add_argument("--resolution", type=int, default=51)
    if direct_cloth_training:
        parser.add_argument("--resume", type=Path)
        parser.add_argument("--batch-size", type=int, default=16,
                            help="Independent cloth states in each training batch")
        parser.add_argument("--fused-contact-filter", action="store_true",
                            help="Fuse VT/EE page filtering with narrow-phase geometry")
        parser.add_argument("--native-dual-state", action="store_true", default=native_dual_default,
                            help="Use native contact recovery and swept DAT acceptance")
        parser.add_argument("--pcg-baseline", action=argparse.BooleanOptionalAction, default=True,
                            help="Compare native dual-state validation against PCG 5×100 at 120 Hz")
        parser.add_argument("--step-rule", choices=("learned", "smcg"),
                            default="smcg" if native_dual_default else "learned")
        parser.add_argument("--randomize-physics", action=argparse.BooleanOptionalAction,
                            default=native_dual_default,
                            help="Sample independent shell material and FB contact parameters per timestep")
        parser.add_argument("--compile-network", action=argparse.BooleanOptionalAction,
                            default=native_dual_default,
                            help="Compile NeDO forward and backward with TorchInductor")
        parser.add_argument("--inductor-gemm-backends",
                            help="Optional comma-separated Inductor GEMM autotuning backends")
        parser.add_argument("--validate-every", type=int, default=1000)
        parser.add_argument("--log-every", type=int, default=250,
                            help="Emit training progress at this many updates, rounded to a timestep boundary")
        parser.add_argument("--validation-batches", type=int, default=8)
        parser.add_argument("--same-frame-iterations", type=int, default=50,
                            help="Maximum learned corrections per physical timestep (1–50)")
        parser.add_argument("--checkpoint-every", type=int, default=5000)
        parser.add_argument("--wandb-project")
        parser.add_argument("--cuda-graph", action=argparse.BooleanOptionalAction, default=True,
                            help="Capture a same-frame correction and optimizer update (default: enabled)")
        parser.set_defaults(frames=500000)
    args = parser.parse_args()
    if direct_cloth_training:
        if min(args.batch_size, args.validate_every, args.log_every, args.validation_batches, args.checkpoint_every) < 1:
            parser.error("Batch size, validation batches and logging/checkpoint intervals must be positive")
        if not 1 <= args.same_frame_iterations <= 50:
            parser.error("--same-frame-iterations must be between 1 and 50")
        if args.resume and args.weights:
            parser.error("Use either --resume or --weights")
        if args.native_dual_state and args.fused_contact_filter:
            parser.error("Native dual-state training requires the native swept contact search")
        if args.step_rule == "smcg" and not args.native_dual_state:
            parser.error("SMCG requires native dual-state training")
        if args.inductor_gemm_backends and not args.compile_network:
            parser.error("--inductor-gemm-backends requires --compile-network")
    if args.frames < 1 or args.warmup < 0 or args.resolution < 3:
        parser.error("Expected positive timed frames and resolution, and nonnegative warm-up")
    if args.max_step is not None and (not math.isfinite(args.max_step) or args.max_step <= 0):
        parser.error("--max-step must be finite and positive")
    if args.frame_graph and (args.update_graph or args.warmup < 3):
        parser.error("--frame-graph requires at least three warm-up frames and its own capture")

    from enjade import ClothCfg, ClothGridCfg, ContactSettings, PlaneCfg, SceneCfg, ShellMaterial
    from enjade import Simulation, SimulationCfg
    from enjade.common import runtime as gpu

    batch_size = args.batch_size if direct_cloth_training else 8
    sweeps = 1 if direct_cloth_training else 15
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(args.seed)
    weights = args.weights
    if direct_cloth_training and args.resume:
        weights = args.resume
    network_config = {"context_channels": 1} if direct_cloth_training else {}
    direction_only = direct_cloth_training and args.step_rule == "smcg"
    if direction_only:
        network_config["direction_only"] = True
    if weights is None:
        net = LearnedOptimizer(**network_config).to(device)
    else:
        saved = torch.load(weights, map_location="cpu", weights_only=True)
        network_config = dict(saved["config"]["network"])
        parameters = saved["network"]
        if network_config.get("direction_only", False) != direction_only:
            if args.resume or not direction_only:
                parser.error("The checkpoint uses a different step rule; use --weights to initialize SMCG from a learned-step model")
            network_config["direction_only"] = True
        if direction_only:
            parameters = {name: value for name, value in parameters.items()
                          if not name.startswith("scale_head.") and not name.endswith(".bias")}
        if direct_cloth_training and network_config.get("context_channels", 0) != 1:
            if args.resume or network_config.get("context_channels", 0) != 0:
                parser.error("Mixed-dt training requires a checkpoint with the dt context; use --weights to warm-start a context-free model")
            network_config["context_channels"] = 1
            parameters["input_encoder.0.weight"] = torch.nn.functional.pad(parameters["input_encoder.0.weight"], (0, 1))
        net = LearnedOptimizer(**network_config).to(device)
        net.load_state_dict(parameters)
    initialization = {"seed": args.seed, "weights": str(args.weights) if args.weights is not None else None}
    if args.optimized_network:
        if direct_cloth_training and args.compile_network:
            torch.set_float32_matmul_precision("high")
        else:
            torch.backends.cuda.matmul.fp32_precision = "tf32"
        fuse_layer_norms(net)
    if direct_cloth_training:
        from training.batched_muon import BatchedMuon

        matrices_params = [p for p in net.parameters() if p.ndim == 2]
        other_params = [p for p in net.parameters() if p.ndim != 2]
        optimizers = (
            BatchedMuon(matrices_params, lr=1e-4),
            torch.optim.AdamW(other_params, lr=1e-4, fused=True, capturable=True),
        )
    else:
        optimizer = torch.optim.AdamW(net.parameters(), lr=1e-4, fused=True, capturable=True)
    geometry = ClothGridCfg(vertices_per_side=args.resolution, size=0.24)
    material = ShellMaterial(thickness=0.001)
    lower, upper = (0.0015, 0.0035) if args.close_contact else (0.012, 0.017)
    scene = SceneCfg(
        planes={"floor": PlaneCfg()},
        cloth={
            "lower": ClothCfg(geometry=geometry, material=material, position=(0., 0., lower)),
            "upper": ClothCfg(geometry=geometry, material=material, position=(0., 0., upper)),
        },
        contact=ContactSettings(normal_form="fb", self_contact=True, friction=0.5,
                                margin=args.contact_margin, soft_contact_width=0.0001),
    )
    cfg = SimulationCfg(dt=1 / 120, sweeps=sweeps)
    cfg.solver.hybrid_dat_coordinates = None
    cfg.solver.linesearch = args.native_linesearch
    if direct_cloth_training and args.native_dual_state:
        cfg.solver.inner = 100
    sim = Simulation(scene, cfg=cfg, cache_capacity=args.cache_capacity, cache_slack=args.cache_slack,
                     num_envs=batch_size)
    world = sim.worlds[0]
    contact_settings = {
        "radius_m": float(world.settings.numpy()[0]),
        "packed_mesh_margin_m": float(world.settings.numpy()[1]),
        "packed_plane_margin_m": float(world.settings.numpy()[10]),
        "collision_padding_m": float(world.collision_padding),
        "cache_slack_m": sim.cache_slack,
    }
    owners = sim._solvers
    n = sim.worlds[0].model.soft_vertex_count
    native = [owner.assembly.data for owner in owners]
    if any(x.bodies or x.is_mpm or x.solver_soft != n or x.geometry_n != n for x in native):
        raise ValueError("Benchmark requires identical cloth-only topology")
    rows = sim.worlds[0].model.surface_triangles
    faces = torch.as_tensor(rows.numpy() if hasattr(rows, "numpy") else rows,
                            dtype=torch.long, device=device)
    edges = torch.cat((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    edges = edges.sort(dim=1).values.unique(dim=0)
    ids = torch.arange(n, device=device)
    edges = torch.cat((edges, edges.flip(1), torch.stack((ids, ids), dim=1))).T
    graph = SymmetricTritonGraph.build(torch.cat([edges + b * n for b in range(batch_size)], dim=1), n * batch_size)
    pinned = torch.zeros(n, dtype=torch.bool, device=device)
    statuses = [torch.from_dlpack(x.integration.status)[:, 2] for x in owners]
    native_stream = gpu.Stream(handle=torch.cuda.current_stream(device).cuda_stream)
    worker_streams = [] if args.serial else sim._batch_streams
    torch_workers = [torch.cuda.ExternalStream(s.cuda_stream, device=device) for s in worker_streams]
    start_event = torch.cuda.Event()
    completed = [torch.cuda.Event() for _ in torch_workers]

    def native_stage(callback):
        if not worker_streams:
            for owner in owners:
                callback(owner)
            return
        start_event.record()
        for owner, stream, worker, done in zip(owners[:-1], worker_streams, torch_workers, completed):
            worker.wait_event(start_event)
            with gpu.stream(stream):
                callback(owner)
            done.record(worker)
        callback(owners[-1])
        for done in completed:
            torch.cuda.current_stream().wait_event(done)

    def prepare(owner):
        owner.integration.status[:, 2:].zero_()
        owner.begin_frame()
        owner.prepare_outer(1)
        owner._reset_predictor(False)

    if direct_cloth_training:
        from training.enjade_fixed_states import train
        from training.enjade_cloth_gradient import ClothGradient

        with gpu.stream(native_stream), gpu.concurrent_worlds():
            if args.native_dual_state:
                from training.enjade_dual_training import NativeDualTraining

                gradient = NativeDualTraining(owners, energy_diagonal=direction_only)
                pcg_cfg = SimulationCfg(dt=1 / 120, sweeps=5)
                pcg_cfg.solver.hybrid_dat_coordinates = None
                pcg_cfg.solver.inner = 100
                pcg_cfg.solver.linesearch = True

                def pcg_reference():
                    reference = Simulation(scene, cfg=pcg_cfg, cache_capacity=args.cache_capacity,
                                           cache_slack=args.cache_slack, num_envs=batch_size)
                    return reference, NativeDualTraining(reference._solvers, energy_diagonal=direction_only)
            else:
                gradient = ClothGradient(owners, fused_contact_filter=args.fused_contact_filter)
                pcg_reference = None
            diagnostics = [torch.from_dlpack(x.diagnostic).flatten() for x in native]
            train(args, owners, native_stage, gradient, net, optimizers, network_config,
                  graph, pinned, tuple(gradient.outputs.values()),
                  statuses + diagnostics, saved if args.resume else None,
                  pcg_reference=pcg_reference)
        return

    rhs = [torch.from_dlpack(x.rhs).view(n, 3) for x in native]
    matrices = [cloth_matrix_views(x) for x in native]
    trial = [torch.from_dlpack(x.integration.trial).view(n, 3) for x in owners]
    output = [torch.from_dlpack(x.soft_result).view(n, 3) for x in native]
    error = torch.zeros((), dtype=torch.int32, device=device)
    with torch.no_grad():
        previous = torch.zeros((batch_size, n, 3), device=device)
        history = net.initial_history(previous)
        initial_scale = net.initial_scale
    graph_replay = None
    capture_stream = torch.cuda.Stream() if args.update_graph else None
    dispatched = 0

    def update():
        gradient = -torch.stack(rhs)
        current = torch.stack(trial)
        inputs = History(history.last_gradient, current - previous, history.log_scale)
        proposal, next_history = net(gradient=gradient, history=inputs, pinned=pinned, graph=graph)
        fraction = args.max_step / proposal.abs().amax(dim=(1, 2), keepdim=True).clamp_min(args.max_step)
        step = proposal * fraction
        with torch.no_grad():
            residuals = torch.stack([
                apply_cloth_matrix_views(views, delta) - b
                for views, delta, b in zip(matrices, step.detach(), rhs)
            ])
            residuals /= gradient.square().mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-6)
        optimizer.zero_grad(set_to_none=True)
        step.backward(residuals / batch_size)
        optimizer.step()
        with torch.no_grad():
            history.last_gradient.copy_(next_history.last_gradient)
            history.log_scale.copy_(next_history.log_scale + fraction.log())
            previous.copy_(current)
            torch._foreach_copy_(output, list(step.unbind(0)))

    def frame():
        nonlocal graph_replay, dispatched
        native_stage(prepare)
        torch.stack(trial, out=previous)
        history.last_gradient.zero_()
        history.log_scale.fill_(math.log(initial_scale))
        for iteration in range(sweeps):
            if graph_replay is not None:
                graph_replay.replay()
            elif args.update_graph and dispatched == 3:
                graph_replay = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph_replay, stream=capture_stream):
                    update()
                graph_replay.replay()
            else:
                update()
            dispatched += 1
            def finish(owner):
                last = iteration == sweeps - 1
                if last:
                    owner.finish_outer(owner.final_accept)
                else:
                    owner.finish_outer()
                if last:
                    owner.commit_frame()
                else:
                    owner.prepare_outer(0)
                    owner._reset_predictor(False)

            native_stage(finish)
        for status in statuses:
            error.bitwise_or_(status.squeeze())

    def check_error(frame_number):
        native_status = int(error)
        if not native_status:
            return
        if args.stop_on_native_error:
            report = {"first_failed_frame": frame_number, "native_status": native_status,
                      "direct_cloth_training": direct_cloth_training,
                      "world_status": torch.cat(statuses).tolist(), "cache_capacity": args.cache_capacity,
                      "max_step_m": args.max_step, "contact_settings": contact_settings,
                      "initialization": initialization}
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            print(report, flush=True)
        raise RuntimeError(f"Native benchmark status: {native_status}")

    with gpu.stream(native_stream), gpu.concurrent_worlds():
        for index in range(args.warmup):
            frame()
            if args.stop_on_native_error:
                check_error(index + 1)
        torch.cuda.synchronize()
        if int(error):
            raise RuntimeError(f"Native warm-up status: {int(error)}")
        warmup_keys = world.contact_snapshot(forces_only=True)["keys"][:, 0]
        if args.frame_graph:
            frame_graph = torch.cuda.CUDAGraph()
            stream = torch.cuda.Stream()
            with torch.cuda.graph(frame_graph, stream=stream), gpu.stream(gpu.Stream(handle=stream.cuda_stream)):
                frame()
            advance = frame_graph.replay
        else:
            advance = frame
        started = time.perf_counter()
        for index in range(args.frames):
            advance()
            if args.stop_on_native_error:
                check_error(args.warmup + index + 1)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
    if int(error):
        raise RuntimeError(f"Native benchmark status: {int(error)}")

    contacts = sim.worlds[0].contact_snapshot(forces_only=True)
    keys = contacts["keys"][:, 0]
    report = {
        "batch": batch_size, "vertices_per_world": n, "vertices_per_update": n * batch_size,
        "timed_frames_per_world": args.frames,
        "warmup_frames": args.warmup, "sweeps": sweeps,
        "close_contact": args.close_contact, "serial": args.serial, "update_graph": args.update_graph,
        "frame_graph": args.frame_graph, "optimized_network": args.optimized_network,
        "native_linesearch": args.native_linesearch,
        "direct_cloth_training": direct_cloth_training,
        "max_step_m": args.max_step,
        "contact_settings": contact_settings,
        "initialization": initialization,
        "updates": args.frames * sweeps, "elapsed_s": elapsed,
        "updates_per_s": args.frames * sweeps / elapsed,
        "world_frames_per_s": args.frames * batch_size / elapsed,
        "example_world_warmup_mesh_contacts": int((warmup_keys >= 0).sum()),
        "example_world_warmup_plane_contacts": int((warmup_keys < 0).sum()),
        "example_world_mesh_contacts": int((keys >= 0).sum()),
        "example_world_plane_contacts": int((keys < 0).sum()),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(args.output.read_text())


if __name__ == "__main__":
    main()
