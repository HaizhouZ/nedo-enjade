"""Train the official two-head optimizer with the frozen Schur energy and post-trial SOC-FB penalty."""
import argparse
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import fb
from learned_rms import LearnedOptimizer, RMS_CONFIG
import torch
from nedo.config import inference_weights, load_checkpoint, save_checkpoint
from nedo.train import runner

OBJECTIVE = 'enjade-frozen-schur-natural-post-soc-fb-v1-adaptive-warm-physical-time'


def train(output, steps):
    cfg = fb.load_train_config(Path(os.environ['O']) / 'train.yaml')
    batch_size = int(os.environ.get('NEDO_BATCH', '8'))
    cfg = replace(cfg, seed=int(os.environ["RMS_ARM"].removeprefix("seed")), solver=replace(cfg.solver, initialization="adaptive"), train=replace(cfg.train, pool_size=batch_size, batch_size=batch_size))
    torch.manual_seed(cfg.seed)
    generator = torch.Generator().manual_seed(cfg.seed)
    device = torch.device('cuda:0')
    torch.cuda.set_per_process_memory_fraction((8 << 30) / torch.cuda.get_device_properties(device).total_memory)
    torch.compiler.config.force_cudagraph_gc = False
    network = LearnedOptimizer(**asdict(cfg.network)).to(device).train()
    if os.getenv("NEDO_FUSED_LN","1")=="1":
        from training.triton_layer_norm import fuse_layer_norms
        fuse_layer_norms(network)
    optimizers = runner.build_optimizers(network, cfg.train)
    output.mkdir(parents=True, exist_ok=True)
    path = output / 'checkpoint.pt'
    start, state = 0, None
    if path.exists():
        payload = load_checkpoint(path)
        if payload.get('rms') != RMS_CONFIG or payload.get('objective') != OBJECTIVE or payload['config'] != cfg.to_dict():
            raise ValueError('Checkpoint objective or config mismatch')
        start, state = payload['step'], payload['pool']
        network.load_state_dict(payload['network'])
        for name, opt in optimizers.items():
            opt.load_state_dict(payload['optimizers'][name])
        generator.set_state(payload['sampler_rng'])
    else:
        save_checkpoint(output/'initial.pt',dict(network=network.state_dict(), step=0))
    (output/'protocol.json').write_text(json.dumps(dict(objective=OBJECTIVE, rms=RMS_CONFIG, config=cfg.to_dict(), enjade=dict(warmstart_mesh=True, warmstart_plane=True, hybrid_dat="auto", trial="adaptive", device_graph=True, seed_velocity="recorded_m_per_s", predictor_previous="copy_current", boundary_clock="linear_physical_time", dt=1/300, training_linesearch=False)),indent=2))
    optim = runner.GraphedOptimizers(optimizers, network, device, batch_size)
    pool = fb.Pool(cfg, network, device, generator, saved=state, step=start)
    batch = fb.Batch(network)
    mark = time.monotonic()
    last_step = start
    for step in range(start+1,steps+1):
        if getattr(pool,'replay_start',None) and pool.source=='human_layered':
            replay=pool.replay_start
            replay.update(rms=RMS_CONFIG, config=cfg.to_dict(), network=network.state_dict(),
                          optimizers={k:v.state_dict() for k,v in optimizers.items()}, objective=OBJECTIVE)
            save_checkpoint(Path(os.environ['NEDO_PHASE_TRACE'])/'transition.pt',replay)
            pool.replay_start=None
        fb.pause_if_requested(torch.cuda.synchronize)
        rate = runner.learning_rate(cfg.train,step)
        optim.set_lr(rate)
        ids = torch.randperm(len(pool.episodes),generator=generator)[:batch_size].tolist()
        completed, _, finite = batch.iterate_and_backward(pool.episodes,ids)
        accepted = {i for i,_ in completed} if finite else set()
        for i in ids:
            if i not in accepted:
                pool.reset(i,step)
        if accepted:
            optim.step([p.grad for p in network.parameters()],batch_size)
            pool.accept_many(completed,step)
        if step == start+1 or step % cfg.train.log_every == 0 or step == steps:
            now = time.monotonic()
            record = dict(step=step, learning_rate=rate, steps_per_s=(step-last_step)/(now-mark),
                          **network.attention_stats(finite),
                          **batch.metrics())
            mark, last_step = now, step
            with (output/'train.jsonl').open('a') as f:
                print(json.dumps(record,allow_nan=False), file=f)
            print(record,flush=True)
        pool.prepare_pending()
        if step % cfg.train.save_every == 0 or step == steps:
            payload = dict(rms=RMS_CONFIG, config=cfg.to_dict(), step=step, network=network.state_dict(),
                           optimizers={k:v.state_dict() for k,v in optimizers.items()},
                           pool=pool.checkpoint(), sampler_rng=generator.get_state(),objective=OBJECTIVE)
            save_checkpoint(path,payload)
            weights=output/f'weights_{step:06d}.pt'
            save_checkpoint(weights,dict(**inference_weights(payload),iteration=step,objective=OBJECTIVE,rms=RMS_CONFIG))
            if step == 10000 or step % 50000 == 0 or step == steps:
                subprocess.run([sys.executable,str(Path(__file__).with_name('pd_validate.py')),
                                str(weights),str(output/f'val_{step:06d}.json')],check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('--steps',type=int,default=500000)
    args=parser.parse_args()
    # Only long-lived imported modules are present; keep the per-pool collection
    # focused on the short-lived graphs, solver worlds and tensor bindings.
    import gc
    gc.collect()
    gc.freeze()
    with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):
        train(args.output,args.steps)
