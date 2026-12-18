"""Single training loop for NeDO-FB."""

from .yielding import pause_if_requested
import json
import subprocess
import sys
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
        min(1.0, (8 << 30) / torch.cuda.get_device_properties(device).total_memory)
    )
    torch.compiler.config.force_cudagraph_gc = False
    network = build_model(device, data).train()
    torch.manual_seed(cfg.seed)  # Isolate initialization from the sampling stream.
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
    mark = time.monotonic()
    last = start
    for step in range(start + 1, steps + 1):
        pause_if_requested(torch.cuda.synchronize)
        rate = optim.learning_rate(cfg, step)
        optimizer.set_lr(rate)
        ids = torch.randperm(len(pool.episodes), generator=generator).tolist()
        completed, _, finite = batch.iterate_and_backward(pool.episodes, ids)
        accepted = {i for i, _ in completed} if finite else set()
        for i in ids:
            if i not in accepted:
                pool.reset(i, step)
        if accepted:
            optimizer.step([p.grad for p in network.parameters()], cfg.batch_size)
            pool.accept_many(completed, step)
        if step in (start + 1, steps) or step % cfg.log_every == 0:
            now = time.monotonic()
            record = dict(
                step=step,
                learning_rate=rate,
                steps_per_s=(step - last) / (now - mark),
                **batch.metrics(),
            )
            with (output / "train.jsonl").open("a") as f:
                print(json.dumps(record, allow_nan=False), file=f)
            with (output / "coefficients.bin").open("ab") as f:
                batch.smcg_samples.tofile(f)
            print(record, flush=True)
            mark, last = now, step
        pool.prepare_pending()
        if step % cfg.save_every == 0 or step == steps:
            common = checkpoint(step)
            weights = output / f"weights_{step:06d}.pt"
            save(weights, **common)
            if (
                step == cfg.save_every
                or step % cfg.validate_every == 0
                or step == steps
            ):
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "training.nedo_fb",
                        "validate",
                        str(weights),
                        str(output / f"val_{step:06d}.json"),
                    ],
                    check=True,
                )
