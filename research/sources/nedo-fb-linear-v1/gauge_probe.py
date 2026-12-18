"""Local change of coordinates only. The physical trial is evaluated once by the original network."""
from audit import *
from copy import deepcopy

def evaluate_gauge(net,world,h,pre,g,c):
    x,_=features(pre,h,world.mask)
    x=x.clone()
    x[...,6:]/=c
    z=net.input_encoder(x.flatten(0,1))
    for block in net.blocks:z=block(z,world.graph)
    z=net.output_norm(z).reshape(*x.shape[:2],-1)
    from training.nedo_fb.model import NormalizeBackward
    d=NormalizeBackward.apply(net.direction_head(z))
    ds=NormalizeBackward.apply(net.scale_head(z.mean(1,keepdim=True)))
    dx=d*((h.log_scale+ds).exp()*c)
    ps=dict(net.named_parameters())
    grad=dict(zip(ps,autograd.grad(dx,tuple(ps.values()),g)))
    return dx.detach(),{k:stats([v for n,v in grad.items() if n.startswith(k)]).item() for k in ['','input_encoder','blocks','output_norm','direction_head','scale_head']}
def test():
    step=500000
    a=build_model('cuda',read(run/'weights_500000.pt')).eval()
    b=deepcopy(a)
    c=1024
    with torch.no_grad():
        b.input_encoder[0].weight[:,6:]*=c
        b.direction_head[-1].weight.div_(c)
        b.direction_head[-1].bias.div_(c)
    sampler=fb.RecordedRolloutSampler(roots,split='val',seed=CONFIG.seed)
    rows=[]
    for family in sorted(sampler.catalog):
        pause_if_requested(torch.cuda.synchronize)
        area=sampler.area=fb.Area()
        with area:
            sample=sampler.sample_batch(family,batch_size=1,max_attempts=32)[0]
            world=fb.WorldBatch([sample],a,1)
        world.prepare([0],[0])
        for t in range(1,16):
            pause_if_requested(torch.cuda.synchronize)
            with torch.no_grad():
                h=History(*(x.detach().clone() for x in world.hist))
                pre=-world.force().detach().clone()
                ok=world.run([0],train=False)[0]
                q,g,*_=world.local.score(world,world.force())
            if not ok[0] or not torch.isfinite(g).all() or not torch.isfinite(q).all(): break
            x0,r0=evaluate_gauge(a,world,h,pre,g,1)
            x1,r1=evaluate_gauge(b,world,h,pre,g,c)
            rows.append(dict(family=family,t=t,orig=r0,scaled=r1,max_dx_error=(x1-x0).abs().max().item(),max_replay_error=(x0-world.hist.last_update).abs().max().item()))
        torch.cuda.synchronize()
        del world,sample
        gc.collect()
    (folder/'gauge.json').write_text(json.dumps(rows,allow_nan=False))
    print(len(rows),max(r['max_dx_error'] for r in rows),max(r['max_replay_error'] for r in rows))
    for k in rows[0]['orig']:
        print(k,statistics.median(r['orig'][k] for r in rows),statistics.median(r['scaled'][k] for r in rows))
with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):test()
