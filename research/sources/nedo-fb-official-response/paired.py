"""Within-state probes. Freeze the effective RMS after peak correction, not the original RMS alone."""
from pathlib import Path
import os
import torch
import fb
from nedo.nn import network as nn
from nedo.state import History
from triton_graph import SymmetricTritonGraph
from calibration import save
from response import base_square,inputs
out=Path(os.environ['OUT'])
@torch.no_grad()
def run():
    net=nn.LearnedOptimizer().eval().cuda()
    net.load_state_dict(torch.load('../weights_500000.pt',map_location='cpu',weights_only=True)['network'])
    cache=[]
    def record(module,args,out):
        cache[:] = [out]
    handle=net.direction_head[-1].register_forward_hook(record)
    results=[]
    for scene in ('mesh','plane'):
        data=torch.load(out/'data'/f'{scene}_frozen_states.pt',map_location='cpu',weights_only=True)
        e=data['edges'].cuda()
        e=torch.cat([e,e.flip(0)],1)
        mask=data['mask'].cuda()
        n=data['steps'].size(1)
        b=8
        graph=SymmetricTritonGraph.build(torch.cat([e+j*n for j in range(b)],1),n*b)
        for offset in range(0,len(data['meta']),b):
            g,prev,last,s,seed=data['steps'][offset:offset+b].cuda().split(3,-1)
            h=History(prev,last,s[:,:1])
            idx=torch.arange(b,device=g.device)
            peak=g.abs().flatten(1).argmax(1)
            I=idx,peak//3,peak%3
            r=nn.free_rms(g,mask)
            m=mask[None,:,None]
            rr=base_square(g,m,r)
            for label,k in [('baseline',0.),('cold6',6.),('cold8',8.),('leaky6',6.),('algebraic6',6.),('tail6',6.)]:
                def observe(mult,fixed):
                    a=g.clone()
                    a[I]*=mult
                    rms=r if fixed else nn.free_rms(a,mask)
                    args=(a,h,m,rms,h.log_scale.exp())
                    f=inputs(*args,k,fixed_base=rr if fixed else None,tail=label=="tail6") if k else nn.feature_channels(*args)
                    x,u=net.encode(f.flatten(0,1),graph)
                    raw=cache[0]
                    slope=1-u.square()
                    if label=='tail6':
                        from response import tangent_activation
                        u=tangent_activation(raw)
                        slope=slope.clamp_min(.03)
                    elif label=='leaky6':
                        u=.97*u+.03*raw
                        slope=.97*slope+.03
                    elif label=='algebraic6':
                        u=raw*torch.rsqrt(1.+raw.square())
                        slope=(1.+raw.square()).pow(-1.5)
                    c=net.scale_controller(x.reshape(b,n,-1).mean(1,keepdim=True))
                    scale=(h.log_scale+c).clamp_min(nn.MIN_LOG_SCALE).exp()
                    return f[I],u.reshape(b,n,3)[I],(u.reshape(b,n,3)*scale)[I],slope.reshape(b,n,3)[I]
                f,u,d,slope=observe(1.,False)
                f2,u2,d2,_=observe(2.,False)
                ff,uf,df,_=observe(2.,True)
                vals=torch.stack([g[I],f,u,d*1e6,(ff-f).abs(),(uf-u).abs(),(df-d).abs()*1e6,
                                 (d2-d).abs()*1e6,(d2-d)*g[I].sign()*1e6,slope],1)
                for l,row in enumerate(vals.cpu().tolist()):
                    fr,t,_=data['meta'][offset+l]
                    if t==1:continue # the historical state is identical and nonempty in these tests
                    results.append(dict(scene=scene,frame=fr,t=t,K=int(k),variant=label,**dict(zip('g f u um fixed_feature fixed_direction fixed_um full_um signed_um slope'.split(),row))))
    save(out/'data/paired.csv',results)
if __name__=='__main__':run()
