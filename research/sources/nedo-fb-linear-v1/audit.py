"""Replay the fixed validation panel, retaining physical and parameter cotangents."""
import os, sys, json, gc, math, statistics
from pathlib import Path
from training.nedo_fb import fb
from training.nedo_fb.protocol import CONFIG, read
from training.nedo_fb.model import History, build_model, features
from training.nedo_fb.yielding import pause_if_requested
import torch
from torch import autograd
from torch.nn import functional as F
from training.nedo_fb.optim import build_optimizers, GraphedOptimizers, learning_rate

folder=Path('grad-audit')
seed=int(sys.argv[1])
run=Path(f'seed-{seed}/run')
dataset=Path(os.environ['NEDO_DATASET'])
roots=[dataset/s for s in (dataset/'recorded_roots.txt').read_text().splitlines()]
def stats(g):
    return torch.stack([x.detach().norm() for x in g]).norm()
def rms(x):
    return x.norm()/math.sqrt(x.numel())

def single(net,world,t,case,step):
    h=History(*(x.detach().clone() for x in world.hist))
    pre=-world.force().detach().clone()
    with torch.no_grad():
        ok=world.run([0],train=False)[0]
        q,g,balance,scalar,vector,r=world.local.score(world,world.force())
    row=dict(family=case,outer=t,step=step,valid=bool(ok[0]) and bool(torch.isfinite(g).all() & torch.isfinite(q).all()))
    if not row['valid']:
        return row
    # Identical forward with autograd enabled. Replay the analytical training adjoint.
    heads={}
    def hook(tag):
        def keep(m,i,o):
            heads[tag]=o
        return keep
    handles=[m.register_forward_hook(hook(k)) for k,m in [('dir',net.direction_head),('scale',net.scale_head),('enc',net.input_encoder),('norm',net.output_norm)]]
    dx,_=net(gradient=pre,history=h,pinned=world.mask,graph=world.graph)
    for handle in handles: handle.remove()
    params=dict(net.named_parameters())
    d,s=heads['dir'],heads['scale']
    vd,vs=autograd.grad(dx,(d,s),g,retain_graph=True)
    gradients=autograd.grad(dx,tuple(params.values())+(heads['enc'],heads['norm']),g,retain_graph=True)
    gs=autograd.grad(s,tuple(params.values()),vs,allow_unused=True)
    gs=[torch.zeros_like(x) if y is None else y for x,y in zip(params.values(),gs)]
    grad=gradients[:-2]
    gd=[a-b for a,b in zip(grad,gs)]
    x,_=features(pre,h,world.mask)
    with torch.no_grad():
        enc=[v for name,v in zip(params,grad) if name.startswith('input_encoder.')]
        w0=grad[0]
        data={'trial_N':r.norm()/math.sqrt(world.n),'merit':q[0], 'seed_grad':g.norm(),
            'same_dx_max_abs':(dx-world.hist.last_update).abs().max(),
            'dir_head_adjoint':vd.norm(),'scale_head_adjoint':vs.norm(),
            'dir_rms':rms(d),'dx_rms':rms(dx),'scale_max':world.hist.log_scale.exp().max(),
            'grad_norm':stats(grad),'grad_dir_path':stats(gd),'grad_scale_path':stats(gs),
            'encoded_adjoint':gradients[-2].norm(),'hidden_adjoint':gradients[-1].norm(),
            'encoder_grad_norm':stats(enc),'w0':w0.norm(),'w2':grad[2].norm(),
            'weight_grad_current':w0[:,:3].norm(),'weight_grad_history_gradient':w0[:,3:6].norm(),'weight_grad_history_dx':w0[:,6:].norm(),
            'current_rms':rms(x[:,:,:3]),'prev_g_rms':rms(x[:,:,3:6]),'prev_dx_rms':rms(x[:,:,6:]),
            'encoder_rms':rms(heads['enc']),'hidden_rms':rms(heads['norm']),
            'scale_delta_max':s.abs().max()}
        vals=torch.stack(list(data.values())).tolist()
        row.update(zip(data,vals))
    return row

def panel(step):
    path=run/f'weights_{step:06}.pt'
    net=build_model('cuda',read(path)).eval()
    sampler=fb.RecordedRolloutSampler(roots,split='val',seed=CONFIG.seed)
    actual={}
    ref=json.loads((run/f'val_{step:06}.json').read_text())
    expected={r['family']:(r['clip'],r['frame']) for r in ref['records']}
    rows=[]
    for family in sorted(sampler.catalog):
        pause_if_requested(torch.cuda.synchronize)
        area=sampler.area=fb.Area()
        with area:
            sample=sampler.sample_batch(family,batch_size=1,max_attempts=32)[0]
            world=fb.WorldBatch([sample],net,1)
        world.prepare([0],[0])
        assert expected[family]==(str(sample.clip),sample.check['frame'])
        for t in range(1,16):
            pause_if_requested(torch.cuda.synchronize)
            row=single(net,world,t,family,step)
            rows.append(row)
            if not row['valid']:break
        torch.cuda.synchronize()
        del sample,world
        gc.collect()
    (folder/f'{seed}-{step}.json').write_text(json.dumps(rows,allow_nan=False))
    print('done',step,len(rows),max(r['same_dx_max_abs'] for r in rows if r['valid']),flush=True)

def probe_batch():
    ck=read(run/'checkpoint.pt')
    net=build_model('cuda',ck).train()
    opts=build_optimizers(net,CONFIG)
    for k,opt in opts.items():
        opt.load_state_dict(ck['optimizers'][k])
    generator=torch.Generator().manual_seed(CONFIG.seed)
    device=torch.device('cuda:0')
    updater=GraphedOptimizers(opts,net,device,CONFIG.batch_size)
    rate=learning_rate(CONFIG,ck['step'])
    updater.set_lr(rate)
    pool=fb.Pool(CONFIG,net,device,generator)
    batch=fb.Batch(pool)
    rows=[]
    for j in range(32):
        pause_if_requested(torch.cuda.synchronize)
        ids=torch.randperm(8,generator=generator).tolist()
        completed,_,finite=batch.iterate_and_backward(pool.episodes,ids)
        accepted={i for i,_ in completed} if finite else set()
        for i in ids:
            if i not in accepted:pool.reset(i,j)
        if accepted:
            old=[p.detach().clone() for p in net.parameters()]
            updater.step([p.grad for p in net.parameters()],8)
            with torch.no_grad():
                grad=[p.grad for p in net.parameters()]
                update=[p-a for p,a in zip(net.parameters(),old)]
                rows.append(dict(j=j,valid=len(accepted),total=stats(grad).item(),update=stats(update).item(),
                    params=stats(old).item(),enc=stats(grad[:4]).item(),w0=grad[0].norm().item(),w2=grad[2].norm().item(),
                    cols=[v.norm().item() for v in grad[0].split(3,dim=1)], by_layer={k:g.norm().item() for k,g in zip(dict(net.named_parameters()),grad)}))
            pool.accept_many(completed,j)
        pool.prepare_pending()
    (folder/f'{seed}-batch.json').write_text(json.dumps(dict(step=ck['step'],lr=rate,source=pool.source,rows=rows),allow_nan=False))
    print('batch',ck['step'],rate,len(rows),flush=True)

with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):
    for arg in sys.argv[2:]:
        if arg=='batch':probe_batch()
        else:panel(int(arg))
