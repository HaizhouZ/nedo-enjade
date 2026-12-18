"""Diagnose scale gradients on real frozen rollouts. No optimizer."""
from pathlib import Path
import torch,numpy as np,json,os,sys,gc,csv
import replay as rp
from replay import fb,cfg,ds,here,History,asdict
from scale_order import measure
def sampler(split):
    return fb.RecordedRolloutSampler([ds/x for x in (ds/'recorded_roots.txt').read_text().splitlines()],split=split,seed=317,online_physics=True,quadratic=True)

def head_vjp(net,inputs,g,step,post):
    with torch.enable_grad():
        dx,h,z=measure(net,inputs,post)
        assert torch.equal(dx.detach(),step), (dx.detach()-step).abs().max()
        p=list(net.scale_head.parameters())
        dz=torch.autograd.grad(dx,z,g,retain_graph=True)[0].detach()
        gs=[]
        for i in range(len(dx)):
            vals=torch.autograd.grad(z[i],p,dz[i],retain_graph=(i<len(dx)-1))
            gs.append(torch.cat([t.flatten() for t in vals]))
        G=torch.stack(gs)
    return dz.reshape(-1,3),G,z.detach().reshape(-1,3)

@torch.no_grad()
def audit(fam,ckpt,split,b):
    net=fb.runner.LearnedOptimizer(**asdict(cfg.network)).cuda().eval()
    weights=torch.load(f'run/weights_{ckpt:06}.pt',map_location='cpu',weights_only=True)['network']
    net.load_state_dict(weights)
    sm=sampler(split)
    if split=='val':
        a=json.load(open(here/'rng.json'));sm.rng.setstate((a[0],tuple(a[1]),a[2]))
    area=sm.area=fb.Area()
    with area:
        samples=sm.sample_batch(fam,batch_size=b,max_attempts=32)
        w=fb.WorldBatch(samples,net,b)
    w.prepare(list(range(b)),list(range(b)))
    out=[]
    for k in range(1,16):
        pre=w.force()
        h=w.hist.clone()
        inputs=dict(gradient=torch.where(w.valid(pre)[:,None,None],-pre,0.),history=h,pinned=w.mask,graph=w.graph)
        w.step(False)
        loss,g,q,n,t,r=w.local.score(w,w.force())
        valid=w.result[:b].bool()&torch.isfinite(loss)&torch.isfinite(g).flatten(1).all(1)
        g=torch.where(valid[:,None,None],g,0.)
        d=w.hist.last_update
        a,go,logits=head_vjp(net,inputs,g,d,False)
        z,gn,_=head_vjp(net,inputs,g,d,"stable")
        u,gu,_=head_vjp(net,inputs,g,d,"inward")
        dlog=(d*g).sum(1)
        exact=dlog.double()/torch.cosh(.5*logits.double()).square()
        exact=exact/exact.norm(dim=1,keepdim=True).clamp_min(1e-200)
        diff=(z.double()-exact).norm(dim=1)
        saturated=(torch.tanh(logits*.5).abs()==1).all(1)
        assert diff[valid].max()<1e-4, diff
        # Dot products are before the optimizer, over scale-head parameters only.
        def projection(each,agg):
            s=agg.sum(0)
            return (each@s)/(each.norm(dim=1)*s.norm()).clamp_min(1.e-30)
        a1=projection(gn,go)
        a2=projection(gn,gn)
        cos=(gn*go).sum(1)/(gn.norm(dim=1)*go.norm(dim=1)).clamp_min(1e-30)
        allvals=torch.stack([valid.float(), loss, r.square().sum(-1).mean(1).sqrt(),dlog.sum(1),
               (w.hist.log_scale-h.log_scale).exp().flatten(1).amin(1),a.norm(dim=1),z.norm(dim=1),go.norm(dim=1),gn.norm(dim=1),cos,a1,a2,logits.min(1).values,logits.max(1).values,
               diff.float(),saturated.float(),u.norm(dim=1),gu.norm(dim=1),projection(gn,gu),
               (z*logits).sum(1)],1)
        for j,row in enumerate(allvals.cpu().tolist()):
            if row[0]:out.append([split,fam,ckpt,k,j,*row[1:]])
        if not valid.all():break
    assert all(torch.equal(p.cpu(),weights[n]) for n,p in net.named_parameters())
    print(split,fam,ckpt,len(out),'exact forward',flush=True)
    return out

def main():
    gc.collect();gc.freeze()
    with open(here/'stable_audit.csv','w') as f:
        w=csv.writer(f);w.writerow('split family step outer sample loss force dlog min_gain dz_old dz_new p_old p_new cosine align_old align_new min_z max_z fp64_error all_saturated dz_inward p_inward align_inward radial'.split())
        for step in (250000,270000):
            for split,fam,b in [('val','obstacle',1),('train','obstacle',8),('train','moving_obstacle',8),('train','moving_support_2_layers',8),('train','layered4',8)]:
                w.writerows(audit(fam,step,split,b)); f.flush();gc.collect()
with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):main()
