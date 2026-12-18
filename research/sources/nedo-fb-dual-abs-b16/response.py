"""Frozen observations, paired response and branch tests on the same 60 trial starts."""
from pathlib import Path
import math,sys,torch,numpy as np
from sphere60 import fb,save,ref
from training.nedo_fb.model import DualHead,History,feature_channels,free_rms,MIN_LOG_SCALE
sys.path.append(str(Path('../nedo-fb-neural-repair-b16').resolve()))
import diag_world
from diag_trace import step,make_replay,rms,peak,cosine,sources
def load(kind,k):
    x=DualHead(kind!='old').cuda().eval()
    base=Path('../nedo-fb-natural-schur-soc-500k' if kind=='old' else 'absolute')
    ck=torch.load(base/'run'/f'weights_{k:06d}.pt',map_location='cpu',weights_only=True)
    x.load_state_dict(ck['network'])
    return x
def heads(net,g,h,mask,graph,withabs=True):
    prev=History(h[...,:3],h[...,3:6],torch.where(h[:,:1,9:]>0,h[:,:1,6:9],math.log(net.initial_scale)))
    size=free_rms(g,mask)
    f=feature_channels(g,prev,mask[None,:,None],size,prev.log_scale.exp())
    if net.absolute:
        a=size.log1p() if withabs else size*0
        f=torch.cat((f,a.expand_as(f[...,:1])),-1)
    x,d=net.encode(f[0],graph)
    u=net.scale_controller(x.mean(0)[None,None,:])
    l=(prev.log_scale+u).clamp_min(MIN_LOG_SCALE)
    return d[None],l,u
@torch.no_grad()
def response(k,tag):
    net=load(tag,k)
    diag_world.load_model=lambda _:net
    src,ini=sources()
    w,probe,net=diag_world.build(None,src)
    o=w.owners[0];o.pcg.initialize=o.assembly.call_prefix=o.assembly.call_material=diag_world.no_assembly
    amp=torch.ones((),device='cuda')
    def reset(fr):
        probe.prepare(fr)
        w.prepare([0],[0])
    def test():
        g=-w.force()
        h=w.hist.clone()
        d,l,u=heads(net,g,h,w.mask,w.graph)
        s=l.exp()
        dx=s*d
        f0=free_rms(g,w.mask)
        a=dict(rms_g=f0,head=rms(d),scale=rms(s),move=rms(dx),dmax=peak(dx),
               dir_sat=(d.abs()>.99).float().mean(),dir_sat_mass=(d.square()*(d.abs()>.99)).sum()/d.square().sum().clamp_min(1e-30),
               ctrl_slope=(1.-((u+1.)*.5).square()).mean(),
               input_sat_mass=(g.square()*(g.abs()>26.4665*f0)).sum()/g.square().sum().clamp_min(1e-30))
        for m in (2,4):
            d1,l1,u1=heads(net,m*g,h,w.mask,w.graph)
            r=str(m)
            a['dir'+r]=rms(s*d1)/rms(dx)
            a['scale'+r]=rms(l1.exp()*d)/rms(dx)
            a['total'+r]=rms(l1.exp()*d1)/rms(dx)
            a['cos'+r]=cosine(dx,l1.exp()*d1)
        z,_=step(w,net,amp,score=False)
        a.update(valid=z['ok'],net=z['net'],force=z['force'],soc=z['soc'],mismatch=(z['raw']-a['move']).abs())
        return a,torch.stack([v.reshape(()) for v in a.values()])
    for _ in range(2):
        reset(605);test();w.warm+=1
    play=make_replay(test)
    rows=[]
    for j,fr in enumerate(range(605,1201,10)):
        reset(fr)
        assert np.max(np.abs(w.backend.trials[0][:w.n].cpu().numpy()-ini[j]))<1e-6
        for t in range(1,16):
            z=play()
            rows.append(dict(frame=fr,t=t,**z))
            if not z['valid']:break
    assert max(z['mismatch'] for z in rows)<1e-6
    save(f'tests/{tag}_{k:06d}_response.csv',rows)
    for t in (1,2,5,8,15):
        a=[z for z in rows if z['t']==t]
        if a:print(tag,k,t,len(a),*['%s=%.4g'%(key,np.median([z[key] for z in a])) for key in ['dir2','scale2','total2','dir4','scale4','total4','cos4','dir_sat_mass','ctrl_slope','input_sat_mass','force']],flush=True)
if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction((4<<30)/torch.cuda.get_device_properties(0).total_memory)
    with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):
        response(int(sys.argv[2]),sys.argv[1])
