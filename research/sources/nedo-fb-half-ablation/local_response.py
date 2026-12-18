"""Fixed-state force probes, matching ../nedo-fb-response-b16-stable/probe.py.
No simulation, optimizer step or rescaling of the actual production response.
"""
import csv, sys, os, json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from training.nedo_fb import model
from training.nedo_fb.triton_graph import SymmetricTritonGraph

@torch.no_grad()
def check(w):
    net,k=model.load_eval(w)
    out=w.parent.parent/'response'
    out.mkdir(exist_ok=True)
    rows=[]
    for scene in ['mesh','plane']:
        data=torch.load('../nedo-fb-official-response/data/'+scene+'_frozen_states.pt',map_location='cpu',weights_only=True)
        b=8
        n=data['steps'].size(1)
        edges=data['edges'].cuda()
        e=torch.cat([edges,edges.flip(0)],dim=1)
        graph=SymmetricTritonGraph.build(torch.cat([e+n*j for j in range(b)],1),b*n)
        pin=data['mask'].cuda()
        for start in range(0,len(data['meta']),b):
            g,prev,last,logs,_=data['steps'][start:start+b].cuda().split(3,-1)
            h=torch.cat([prev,last,logs,torch.ones_like(last[...,:1])],-1)
            idx=torch.arange(b,device='cuda')
            peak=g.abs().flatten(1).argmax(1)
            I=(idx,peak//3,peak%3)
            near=torch.zeros_like(g[...,0],dtype=torch.int32)
            near[idx,peak//3]=1
            near.scatter_reduce_(1,e[1].expand(b,-1),near[:,e[0]],reduce='amax')
            size=g.norm(dim=2).masked_fill(near.bool()|pin[None,:],torch.nan)
            i=size.nanmedian(1).indices
            J=(idx,i,g[idx,i].abs().argmax(1))
            assert not near[idx,i].any() and (g[J]!=0).all()
            share=g[I].square()/g.square().sum((1,2))
            def predict(a,hist=h):
                return net(gradient=a,history=hist,pinned=pin,graph=graph)
            def run(p=1.,q=1.):
                a=g.clone()
                a[I]*=p
                a[J]*=q
                return predict(a)
            y=run()
            # A control for the global RMS. Double just one normalized feature.
            x,_=model.features(g,net.unpack(h),pin)
            x[I]*=2
            with patch.object(model,'features',lambda *args:(x,g)):
                yf=predict(g)
            yd=run(2.)
            weak=(run(1.,1.25)[J]-run(1.,.75)[J]).abs()
            remote=(run(2.,1.25)[J]-run(2.,.75)[J]).abs()
            joint=h.clone()
            joint[...,:3]*=2
            yj=predict(2*g,joint)
            vals=torch.stack([share,(yf[I]-y[I]).abs()*1e6,(yd[I]-y[I])*g[I].sign()*1e6,
                  weak*1e6,remote*1e6,(yd[J]-y[J]).abs()*1e6,(yj-y).abs().amax((1,2))*1e6,y[I]*1e6],1)
            for l,line in enumerate(vals.cpu().tolist()):
                frame,t,_=data['meta'][start+l]
                rows.append(dict(scene=scene,frame=frame,t=t,**dict(zip(
                    'share fixed_um signed_um weak_um remote_weak_um drift_um joint_max_um orig_um'.split(),line))))
    warm=[r for r in rows if r['t']!=1]
    high=[r for r in warm if r['share']>=.25]
    assert len(warm)==360 and len(high)==53
    dest=out/f'{k:06}.csv'
    with dest.with_suffix('.tmp').open('w') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
    dest.with_suffix('.tmp').replace(dest)
    print(w,k,'fixed peak median um',np.median([r['fixed_um'] for r in warm]),
          'direct zero',sum(r['fixed_um']==0 for r in warm),
          'joint rescale max um',max(r['joint_max_um'] for r in rows),
          'far ratio',np.median([r['remote_weak_um']/r['weak_um'] for r in high if r['weak_um']>0]))
if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction((4<<30)/torch.cuda.get_device_properties(0).total_memory)
    for w in sys.argv[1:]:check(Path(w))
