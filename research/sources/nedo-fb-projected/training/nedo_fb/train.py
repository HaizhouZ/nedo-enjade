"""Single training loop for NeDO-FB."""

from .yielding import pause_if_requested
import json, math, os, subprocess, sys
import time
import torch
from . import fb, optim
from .protocol import CONFIG as cfg, save, read
from .model import build_model


def train(output, steps, init_seed=None):
    if not 1 <= steps <= cfg.steps:
        raise ValueError("Invalid target step")
    output.mkdir(exist_ok=True, parents=True)
    path = output / "checkpoint.pt"
    data = read(path) if path.exists() else None
    if not data and any(output.iterdir()):
        raise ValueError("Use an empty directory or a matching checkpoint")
    start = data["step"] if data else 0
    saved_seed = data.get("init_seed", cfg.seed) if data else cfg.seed
    if init_seed is None:
        init_seed = saved_seed
    if data and init_seed != saved_seed:
        raise ValueError(f"Initialization seed differs from checkpoint ({saved_seed})")
    if start >= steps:
        raise ValueError("Target step is already reached")
    torch.manual_seed(init_seed)
    generator = torch.Generator().manual_seed(cfg.seed)
    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, (10 << 30) / torch.cuda.get_device_properties(device).total_memory)
    )
    torch.compiler.config.force_cudagraph_gc = False
    network = build_model(device, data).train()
    torch.manual_seed(cfg.seed)  # Isolate initialization from the sampling stream.
    print(
        "model",
        cfg.probe,
        "parameters",
        sum(p.numel() for p in network.parameters()),
        "initial direction equal to normalized gradient and initial beta 0.01",
        flush=True,
    )
    optimizers = optim.build_optimizers(network, cfg)
    if data and start:
        for name, opt in optimizers.items():
            opt.load_state_dict(data["optimizers"][name])
        generator.set_state(data["sampler_rng"])

    def checkpoint(step):
        common = dict(step=step, init_seed=init_seed, network=network.state_dict())
        save(
            path,
            **common,
            optimizers={k: v.state_dict() for k, v in optimizers.items()},
            pool=pool.checkpoint() if step else None,
            sampler_rng=generator.get_state(),
        )
        return common

    if data is None:
        checkpoint(0)  # Can resume even when the GPU is reclaimed during compilation.
    (output / "initialization.json").write_text(json.dumps(dict(init_seed=init_seed)))
    print(
        f"init_seed={init_seed} data_seed={cfg.seed} start={start} target={steps}",
        flush=True,
    )
    (output / "protocol.json").write_text(json.dumps(cfg.metadata(), indent=2))
    optimizer = optim.GraphedOptimizers(optimizers, network, device, cfg.batch_size)
    pool = fb.Pool(
        cfg,
        network,
        device,
        generator,
        saved=data["pool"] if data else None,
        step=start,
    )
    batch = fb.Batch(pool)
    valid_updates=0
    mark = time.monotonic()
    last = start
    replay_s=0.0
    reseed_s=0.0
    rotate_s=0.0
    for step in range(start + 1, steps + 1):
        pause_if_requested(torch.cuda.synchronize)
        rate = optim.learning_rate(cfg, step)
        optimizer.set_lr(rate)
        ids = torch.randperm(len(pool.episodes), generator=generator).tolist()
        before_replay=time.monotonic()
        completed, _, finite = batch.iterate_and_backward(pool.episodes, ids)
        replay_s+=time.monotonic()-before_replay
        accepted = {i for i, _ in completed} if finite else set()
        for i in ids:
            if i not in accepted:
                pool.reset(i, step)
        if finite and batch.used:
            valid_updates+=1
            optimizer.step([p.grad for p in network.parameters()], cfg.batch_size)
        if accepted:
            pool.accept_many(completed, step)
        if step in (start + 1, steps) or step % cfg.log_every == 0:
            now = time.monotonic()
            clips,factor=optimizer.stats.tolist()
            optimizer.stats.zero_()
            record = dict(
                clip_fraction=clips/max(1,valid_updates),
                clip_mean_factor=factor/max(1,valid_updates) if cfg.clip_norm else 1.,
                direction_first_norm=float(network.direction_head[0].weight.detach().norm()),
                scale_first_norm=float(network.scale_head[0].weight.detach().norm()),
                out_norm_gain=float(network.output_norm.weight.detach().norm()),
                step=step,
                readout_norm=float(network.direction_head[-1].weight.detach().norm()),
                direction_grad=float(network.direction_head[-1].weight.grad.norm()),
                controller_grad=float(network.scale_head[-1].weight.grad.norm()),
                controller_norm=float(network.scale_head[-1].weight.detach().norm()),
                parameter_norm=float(
                    torch.stack(torch._foreach_norm(list(network.parameters())))
                    .detach()
                    .norm()
                ),
                learning_rate=rate,
                synchronized_replay_ms=replay_s*1000/(step-last),
                pending_ms=reseed_s*1000/(step-last),
                rotate_ms=rotate_s*1000/(step-last),
                steps_per_s=(step - last) / (now - mark),
                **batch.metrics(),
            )
            record = {
                k: (None if isinstance(v, float) and not math.isfinite(v) else v)
                for k, v in record.items()
            }
            with (output / "train.jsonl").open("a") as f:
                print(json.dumps(record, allow_nan=False), file=f)
            if step <= 6000 or step % 1000 == 0:
                with (output / "trial.bin").open("ab") as f:
                    batch.trial_samples.tofile(f)
            print(record, flush=True)
            valid_updates=0
            mark, last = now, step
            replay_s=reseed_s=rotate_s=0.
        prior=pool.world.capture is not None
        before=time.monotonic()
        pool.prepare_pending()
        elapsed=time.monotonic()-before
        if prior and pool.world.capture is None:rotate_s+=elapsed
        else:reseed_s+=elapsed
        if (
            step % 1000 == 0
            and step % cfg.save_every
            and step not in (1000, 6000, steps)
        ):
            checkpoint(step)
        if step % cfg.save_every == 0 or step in (1000, 6000, steps):
            common = checkpoint(step)
            weights = output / f"weights_{step:06d}.pt"
            save(weights, **common)
            print("saved", weights, flush=True)
            # A separate local worker reads atomic weight snapshots for validation.
