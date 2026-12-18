"""Read-only capture of live training-sample derivatives. No optimizer steps, no validation-frame tuning."""
import csv,os,inspect,textwrap,sys,random,gc
from training.nedo_fb import fb
from training.nedo_fb.model import build_model
from training.nedo_fb.protocol import CONFIG as cfg
from training.enjade_matrix import apply_cloth_matrix_views
from report import save
import numpy as np,torch

def inspect_vjp(w,dx,pre,g,raw,unit,eligible,good,history,sel,full):
    # The last tensor is V. Via V -> alpha*V, the projected model gradient should be <dL/dd,d>.
    d=dx.detach()
    n=w.n
    m=w.net.vector.weight.detach().numel()
    assert w.params[-1] is w.net.vector.weight
    v=w.net.vector.weight.detach().view(1,-1)
    raw_proj=(raw[:,-m:]*v).sum(-1)
    unit_proj=(unit[:,-m:]*v).sum(-1)
    # Reuse existing pre-step assembly. No rejected displacement goes to the collision solver.
    # Check quadratic only: since state will advance, assembly storage can change after advance;
    # a separate hook at pre-advance stores the actual A*d.
    ad,enabled=w.diagnostic_ad
    dtd=(ad*d).sum((1,2))
    gtd=-(pre*d).sum((1,2))
    rad=(g*d).sum((1,2))
    qrad=dtd+gtd
    data=[eligible.float(),good.float(),w.geometry_failure.float(),enabled.float(),(history.abs().amax((1,2))==0).float(),d.square().sum(-1).mean(-1).sqrt(),pre.square().sum(-1).mean(-1).sqrt(),gtd,dtd,qrad,rad,raw.norm(dim=1),unit.norm(dim=1),raw_proj,unit_proj]
    w.inspect_data=torch.stack(data,dim=1)
def shadow(w,full,dx,sel):
    a=full.new_zeros(full.shape)
    a[:,:w.n].index_copy_(0,sel,dx.detach())
    # apply on the already assembled matrix, without changing it
    matrices=[]
    active=[]
    for i,o in enumerate(w.owners):
        enabled=w.local.frozen[o][2]
        matrices.append(apply_cloth_matrix_views(w.local.views[o],a[i],enabled)[:w.n])
        active.append(enabled)
    w.diagnostic_ad=torch.stack(matrices).index_select(0,sel),torch.cat(active).index_select(0,sel)
src=textwrap.dedent(inspect.getsource(fb.WorldBatch.step))
a='valid = self.local.training_quadratic(self, full)'
b='sums, raw, unit = balanced_vjp(dx, views, g)'
assert src.count(a)==src.count(b)==1
src=src.replace(a,a+'\n            shadow(self,full,dx,sel)').replace(b,b+'\n        inspect_vjp(self,dx,pre,g,raw,unit,eligible,good,history,sel,full)')
exec(src,dict(vars(fb),inspect_vjp=inspect_vjp,shadow=shadow),here:={})
fb.WorldBatch.step=here['step']
cols='valid good geometry asm cold drms pre_rms gtd dtad qrad rad gradnorm unitnorm raw_proj unit_proj'.split()
def main():
    arm=cfg.probe
    torch.manual_seed(cfg.seed)
    net=build_model('cuda').train()
    ckpts=[(k,torch.load(f'{arm}/run/weights_{k:06d}.pt',map_location='cpu',weights_only=True)['network']) for k in (6000,50000,400000)]
    gen=torch.Generator().manual_seed(cfg.seed)
    pool=fb.Pool(cfg,net,'cuda',gen)
    samples=[]
    # Rewind the exact same 16 states before each run. No replacement within one short trajectory.
    for stage,name in enumerate(['moving_support_2_layers','moving_obstacle','moving_support_4_layers','obstacle','layered3','human_vto','human_single','human_layered']):
        if stage:
            pool.queue=[name]
            pool.rotate()
        w=pool.world
        assert w.b==16 and name==pool.source
        frames=[s.check['frame'] for s in w.samples]
        rng=np.random.default_rng(963)
        perms=[rng.permutation(16).tolist() for _ in range(10)]
        ids=list(range(16))
        for k,state in ckpts:
            net.load_state_dict(state)
            for s,fr in zip(w.samples,frames):s.probe.prepare(fr)
            w.prepare(ids,ids)
            alive=set(ids)
            count=0
            for t,perm in enumerate(perms,1):
                if not alive:break
                # A rejected sample may never be advanced into a second untrusted query.
                # Reinitialize inactive lanes before another call. Exclude them from all statistics.
                if len(alive)<16:
                    off=sorted(set(ids)-alive)
                    for j in off:w.samples[j].probe.prepare(frames[j])
                    w.prepare(off,off)
                ok,finite,_,_=w.run(perm,train=True)
                assert finite
                d=w.inspect_data.cpu().numpy()
                for i,j in enumerate(perm):
                    if j not in alive:continue
                    r=dict(arm=arm,source=name,idx=j,frame=frames[j],step=k,outer=t,**{c:float(x) for c,x in zip(cols,d[i])})
                    assert bool(r['valid'])==bool(ok[i])
                    samples.append(r)
                    count+=1
                    if not ok[i]:alive.remove(j)
            print(arm,k,name,len(alive),'of 16 finished, observations',count,flush=True)
        del w
        save(f'diagnosis/{arm}_training.csv',samples)
if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction((11<<30)/torch.cuda.get_device_properties(0).total_memory)
    torch.compiler.config.force_cudagraph_gc=False
    with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):main()
