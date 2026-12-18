"""Frozen-network VJP measurements, no optimizer and no state carried between replays."""
import json,gc,sys
from pathlib import Path
import torch
import replay as rp
from replay import fb,History,ds,here,cfg,asdict
def asvec(x):return x.detach().reshape(-1).tolist()
def norm(x):return float(x.detach().double().norm())
def sim(sampler,state,step,side=0.,target=8):
    net=fb.runner.LearnedOptimizer(**asdict(cfg.network)).cuda().eval()
    weights=torch.load(f'run/weights_{step:06}.pt',map_location='cpu',weights_only=True)['network']
    net.load_state_dict(weights)
    sampler.rng.setstate(state)
    area=sampler.area=fb.Area()
    with area:
        sample=sampler.sample_batch('obstacle',batch_size=1,max_attempts=32)[0]
        w=fb.WorldBatch([sample],net,1)
    assert sample.check['frame']==3 and str(sample.clip)=='obstacle/obstacle-0000-r.npz'
    w.prepare([0],[0])
    o=w.owners[0]
    zstore={}
    def head(module,inputs,output):
        zstore['logits']=output
    net.scale_head.register_forward_hook(head)
    k=0
    def edit(module,inputs,kw,output):
        d,h=output
        if k==target and side!=0.:
            ls=h.log_scale+side
            d=d*torch.exp(ls-h.log_scale)
            return d,History(h.last_gradient,d,ls)
    net.register_forward_hook(edit,with_kwargs=True)
    results=[]
    for k in range(1,16 if side==0. else target+1):
        pre=-w.force().clone()
        h=w.hist.clone()
        w.step(False)
        loss,g,quad,cn,ct,r=w.local.score(w,w.force())
        g=g.detach().clone()
        assert bool(w.result[0].item())
        ig=w.hist.log_scale-h.log_scale
        stepvec=w.hist.last_update.detach()
        qg=w.local.frozen[o][1]
        dlog=(g*stepvec).double().sum(1)
        qlog=(qg*stepvec[0]).double().sum(0)
        z=zstore['logits']
        slope=1.-torch.tanh(z/2).square()
        rec=dict(k=k,step=step,log_shift=side,loss=loss.item(),q=quad.item(),soc=(cn+ct).item(),force=rp.norm(r),
                 grad_q=asvec(qlog),grad_soc=asvec(dlog-qlog),grad_ls=asvec(dlog),gain=asvec(ig.exp()),z=asvec(z),slope=asvec(slope),max_mm=float(stepvec.norm(dim=-1).max()*1000))
        if side==0.:
            with torch.enable_grad():
                d,hn=net(gradient=pre,history=h,pinned=w.mask,graph=w.graph)
                assert torch.allclose(d,stepvec,rtol=3.e-5,atol=2.e-7)
                # VJP for exactly the two NormalizeBackward operators used by the trainer.
                pars=list(net.scale_head.parameters())
                dl,zg,*pg=torch.autograd.grad(d,[hn.log_scale,zstore['logits'],*pars],g)
                exp_grad=(dl/dl.norm().clamp_min(1e-25))*slope
                assert torch.allclose(zg,exp_grad,rtol=1e-4,atol=5e-7)
                rec.update(dl_norm=norm(dl),dz=asvec(zg),dz_norm=norm(zg),head_norm=norm(torch.cat([p.flatten() for p in pg])))
        results.append(rec)
    assert all(torch.equal(p.cpu(),weights[n]) for n,p in net.named_parameters())
    return results
@torch.no_grad()
def main():
    gc.collect();gc.freeze()
    sampler=fb.RecordedRolloutSampler([ds/x for x in (ds/'recorded_roots.txt').read_text().splitlines()],split='val',seed=317,online_physics=True,quadratic=True)
    v=json.loads((here/'rng.json').read_text());st=(v[0],tuple(v[1]),v[2])
    data={}
    for step in (250000,200000,270000):
        a=sim(sampler,st,step);data[str(step)]=a
        for r in a[4:10]:
            print(step,r['k'],'loss %.4g force %.4g dlog %.4g raw norm %.4g dz %.6f head %.5g'%(r['loss'],r['force'],sum(r['grad_ls']),r['dl_norm'],r['dz_norm'],r['head_norm']),flush=True)
        gc.collect()
    data['scan']=[]
    for shift in (-1.,-.6,-.2,-.05,-.01,.01,.05,.2):
        a=sim(sampler,st,250000,shift)
        data['scan'].append(a[-1])
        print('delta',shift,'q soc total force',*[round(a[-1][k],4)for k in ('q','soc','loss','force')],flush=True)
        gc.collect()
    (here/'signal.json').write_text(json.dumps(data,indent=1,allow_nan=False))
with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):main()
