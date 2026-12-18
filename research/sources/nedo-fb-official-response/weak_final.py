"""Paired sensitivity of a non-neighbor of the force peak to its own load."""
from pathlib import Path
import csv,os
import torch
import fb
from nedo.nn import network as nn
from nedo.state import History
from triton_graph import SymmetricTritonGraph
from normalize import features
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
            near=torch.zeros_like(g[...,0],dtype=torch.int32)
            near[idx,peak//3]=1
            near.scatter_reduce_(1,e[1].expand(b,-1),near[:,e[0]],reduce='amax')
            # Median-sized vertex chosen before any perturbation, free & outside the peak's 1-hop neighborhood.
            size=g.norm(dim=2).masked_fill(near.bool()|mask[None,:],torch.nan)
            i=size.nanmedian(1).indices
            assert not near[idx,i].any()
            J=(idx,i,g[idx,i].abs().argmax(1))
            assert (g[J]!=0).all()
            energy=g[I].square()/g.square().sum((1,2))
            for label,k,r in [('baseline',0.,0.),('cold6',6.,-.25),('cold8',8.,-.25),('leaky6',6.,-.25),('algebraic6',6.,-.25),('tail6',6.,-.25)]:
                def observe(peak_factor,local_factor):
                    a=g.clone()
                    a[I]*=peak_factor
                    a[J]*=local_factor
                    rms=nn.free_rms(a,mask)
                    args=(a,h,mask[None,:,None],rms,h.log_scale.exp())
                    f=features(*args,k,.5,r) if k else nn.feature_channels(*args)
                    if label=='tail6':
                        from response import inputs,tangent_activation
                        f=inputs(*args,k,tail=True)
                    x,u=net.encode(f.flatten(0,1),graph)
                    if label=='tail6': u=tangent_activation(cache[0])
                    if label=='leaky6': u=.97*u+.03*cache[0]
                    if label=='algebraic6': u=cache[0]*torch.rsqrt(1.+cache[0].square())
                    c=net.scale_controller(x.reshape(b,n,-1).mean(1,keepdim=True))
                    scale=(h.log_scale+c).clamp_min(nn.MIN_LOG_SCALE).exp()
                    return f[J],u.reshape(b,n,3)[J],(u.reshape(b,n,3)*scale)[J]*1e6
                def sensitivity(p):
                    z,y,d=observe(p,1.)
                    return z.abs(),y,d,*(a-b for a,b in zip(observe(p,1.25),observe(p,.75)))
                a,u,D,f,du,d=sensitivity(1.)
                a2,u2,D2,f2,du2,d2=sensitivity(2.)
                vals=torch.stack([energy,g[I].abs(),g[J].abs(),a,a2,(u2-u).abs(),(D2-D).abs(),f.abs(),f2.abs(),du.abs(),du2.abs(),d.abs(),d2.abs(),(d*g[J]<0).float(),(d2*g[J]<0).float()],1)
                for l,row in enumerate(vals.cpu().tolist()):
                    fr,t,_=data['meta'][offset+l]
                    if t==1:continue
                    results.append(dict(scene=scene,frame=fr,t=t,K=k,R=r,variant=label,**dict(zip('peak_share peak_N local_N feature feature2 dir_drift shift_um df df2 du du2 dy_um dy2_um descent descent2'.split(),row))))
    with (out/'data/weak_final.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]))
        w.writeheader();w.writerows(results)
if __name__=='__main__':run()
