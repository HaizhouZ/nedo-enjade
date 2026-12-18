from pathlib import Path
import fb, torch, math, os, sys
import learned_rms as model
from nedo.state import History
class Trace(model.LearnedOptimizer):
 def forward(self,*,gradient,history,pinned,graph):
    raw=gradient.detach().masked_fill(pinned[None,:,None],0)
    x=torch.cat((raw/.01,history.last_gradient/.01,history.last_update/1e-5),dim=-1).flatten(0,1)
    q,k=self.qk(torch.asinh(x)).view(-1,2,4,4).unbind(1)
    v=self.value(x).view(-1,4,12)
    if mode=='uniform_local':q=q*0
    h=model.local_mix(q,k,v,graph).view(*raw.shape[:2],48)
    u,l,a=self.readout(h)
    z=(a*h).sum(1,keepdim=True)
    mu=h.mean(1,keepdim=True)
    if mode in ('mean','mean_d'):u=self.direction_head(torch.cat((h,mu.expand_as(h)),dim=-1))
    if mode in ('mean','mean_s'):l=self.scale_head(mu)*.5
    d=u.tanh()
    ctl=2*l.tanh()-1
    if mode=='fixed_scale':ctl=torch.zeros_like(ctl)
    logs=(history.log_scale+ctl).clamp_min(-20)
    dx=logs.exp()*d
    score=(h*self.query).sum(-1)/math.sqrt(48)
    peak=a[0,:,0].argmax()
    src,dst=graph.src_idx,graph.dst_idx
    sim=(q.index_select(0,dst)*k.index_select(0,src)).sum(-1)*.5
    mx=q.new_full(q.shape[:2],-torch.inf)
    mx.scatter_reduce_(0,dst[:,None].expand_as(sim),sim,'amax',include_self=True)
    e=(sim-mx.index_select(0,dst)).exp()
    den=torch.zeros_like(mx).index_add_(0,dst,e)
    h_norm=h.norm(dim=-1)
    y=dx.norm(dim=-1)
    f=raw.norm(dim=-1)
    stats=dict(fmax=f.max(),fpeak=f[0,peak],fin=f.square().mean().sqrt(),fprior=history.last_gradient.norm(dim=-1).max(),
       peak=a.max(),num=1/a.square().sum(),margin=score.topk(2).values.diff().abs().squeeze(),pooled=z.norm(),avg=mu.norm(),
       local_peak=(1/den).mean(),local_select=(1/den[peak]).mean(),hmax=h_norm.max(),hmed=h_norm.median(),hs=h_norm[0,peak],
       usat=(d.abs()>.99).float().mean(),aligned=dx.mean(1).norm()/y.square().mean().sqrt().clamp_min(1e-30),
       dxmax_mm=y.max()*1e3,dxmed_mm=y.median()*1e3,smax_mm=logs.exp().max()*1e3,
       **{'s'+str(i):logs[0,0,i].exp()*1000 for i in range(3)},**{'ctl'+str(i):ctl[0,0,i] for i in range(3)})
    if mode=='history':
        # Replay observations only. Do not mutate state or change the applied step.
        base_h=model.History
        def alt(p,d):
            g0=history.last_gradient if p else torch.zeros_like(raw)
            d0=history.last_update if d else torch.zeros_like(raw)
            ah=base_h(g0,d0,history.log_scale)
            hh=self.features(raw,ah,graph)
            uu,ll,aa=self.readout(hh)
            cc=2*ll.tanh()-1
            dd=(history.log_scale+cc).clamp_min(-20).exp()*uu.tanh()
            return cc.flatten(),dd.norm(dim=-1).median()*1000,aa.max()
        stats.update(prev_mm=history.last_update.norm(dim=-1).median()*1000)
        for p,d,arm in [(True,False,"no_dx"),(False,True,"no_last"),(False,False,"current")]:
            cc,mm,pk=alt(p,d)
            stats[arm+"_mm"]=mm
            stats[arm+"_peak"]=pk
            for j in range(3):stats[arm+str(j)]=cc[j]
    self.details={key:float(v) for key,v in zip(stats,torch.stack(list(stats.values())).tolist())}
    return dx,History(raw,dx,logs)
src=Path('code/pd_validate.py').read_text().split('"""Fixed starts')[1].split('"""',1)[1].split("if __name__=='__main__':")[0]
src=src.replace('from learned_rms import LearnedOptimizer','LearnedOptimizer=Trace')
src=src.replace('            world=fb.WorldBatch','            if family not in ("moving_support_4_layers","obstacle"):continue\n            world=fb.WorldBatch')
src=src.replace('                if valid:', '''                row.update(net.details)
                row.update(native_status=int(world.status[0]),diag=world.diag[0].tolist())
                if valid:''')
src=src.replace("tmp.write_text(json.dumps(result,allow_nan=False))","tmp.write_text(json.dumps(result,allow_nan=True))")
exec(compile(src,'<validation>','exec'))
step=int(sys.argv[1])
with fb.gpu.stream(fb.gpu.Stream(handle=fb.torch.cuda.current_stream().cuda_stream)):
 for mode in sys.argv[2:]:
  for seed in [318,317]:
   print('starting',seed,mode,flush=True)
   evaluate(Path(f'seed{seed}/run/weights_{step:06d}.pt'),Path(f'failure/{step}_{seed}_{mode}.json'))
