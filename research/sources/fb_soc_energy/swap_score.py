"""Recompute the trial merit under two recovery rules with fixed contact geometry."""
import csv
from pathlib import Path
import numpy as np
import torch

torch.set_num_threads(2)
root = Path('segmented')
def dot(x,y):
    return (x*y).sum(-1)

def stencil(packet, x):
    ids=packet[:,:4].contiguous().view(torch.int32).long()
    valid=(ids>=0)&(ids<len(x))
    weights=packet[:,4:8].double()*valid
    return (x[ids.clamp(0,len(x)-1)]*weights[:,:,None]).sum(1)

def native_force(d,e):
    packet=d['packet']
    step=stencil(packet,d['z'].double()+e)
    mat=packet[:,[11,12,13,12,14,15,13,15,16]].double().view(-1,3,3)
    f=packet[:,8:11].double()-(mat@step[:,:,None]).squeeze(2)
    normal=d['state'][:,4:7].double()
    load=dot(f,normal)
    t=f-normal*load[:,None]
    radius=load.relu()
    area=d.get('area',torch.ones_like(load)).double()
    if d['freeze']:
        radius=dot(d['state'][:,:3].double(),normal).relu()*d['state'][:,7]*area
    scale=(d['mu']*radius/t.norm(dim=1).clamp_min(1e-30)).clamp_max(1)
    return (normal*load.relu()[:,None]+t*scale[:,None])/area[:,None].clamp_min(1e-30)

def score(path):
    with np.load(path) as source:
        d={k:torch.from_numpy(source[k]) for k in source.files}
    n=len(d['mass'])
    x=d['trial'].double()
    rot=torch.stack((-x[:n,1],x[:n,0],x[:n,2]*0),1)
    e=torch.zeros_like(x,requires_grad=True)
    same=d['same']
    for key in ('state','mu','packet','native','old'):
        d[key][~same]=0
    f=native_force(d,e)
    error=(f.detach()-d['native']).abs().max()
    expected=d['native'].double()
    native=expected+(f-f.detach())
    old=d['old']
    K=old[:,8:17].double().reshape(-1,3,3).transpose(1,2)
    soc=old[:,17:20].double()-(K@stencil(old,e)[:,:,None]).squeeze(-1)
    packet=d['post']
    data=d['data'].double()
    normal=torch.nn.functional.normalize(d['post_state'][:,4:7].double(),dim=1)
    mu=data[:,12]
    assert (mu>0).all()
    c=d['c'].double()
    y=stencil(packet,x+e)
    dy=y-data[:,:3]
    slip=dy-normal*dot(normal,dy)[:,None]
    gap=dot(y,normal)-data[:,15]
    step=stencil(packet,d['z'].double()+e)
    ids=packet[:,:4].contiguous().view(torch.int32)
    high=torch.where(packet[:,4:8]!=0,ids,-1).amax(1)
    zones=[(high>=n)&(high<n+2562),high>=n+2562,high<n]
    bulk=d['bulk'].double()
    out=dict(needed=dot(rot,(d['ref'].double()-x[:n])*d['mass']*90000).sum(),
             inert=dot(rot,d['inert']).sum(),error=error,matched=same.sum(),contacts=torch.tensor(len(same)))
    for tag,lam in [('soc',soc),('native',native)]:
        load=dot(lam,normal)
        tangent=lam-normal*load[:,None]
        a=c.sqrt()[:,None]*torch.cat([load[:,None],tangent/mu[:,None]],1)
        gap_fb=gap+(d['q']*c*load).clamp_max(d['width'])+mu*slip.norm(dim=1)
        b=torch.cat([gap_fb[:,None],mu[:,None]*slip],1)/c.sqrt()[:,None]
        z=dot(a,a)+dot(b,b)
        h=2*(a[:,:1]*a[:,1:]+b[:,:1]*b[:,1:])
        norm=h.norm(dim=1)
        root=((z+norm).clamp_min(1e-40).sqrt()+(z-norm).clamp_min(1e-40).sqrt())/2
        phi=torch.cat([root[:,None],h/(2*root[:,None])],1)-a-b
        merit=.5*phi.square().sum()-dot(lam,step).sum()+(e[:n]*bulk).sum()
        descent=-torch.autograd.grad(merit,e,retain_graph=True)[0][:n]
        residual=torch.autograd.grad(dot(lam.detach(),step).sum(),e,retain_graph=True)[0][:n]-bulk
        if tag=='soc':
            out['vjp_error']=(descent+d['grad']).norm()/d['grad'].norm()
            out['rhs_error']=(residual+d['res']).abs().max()
        out[tag+'_rms']=residual.norm()/n**.5
        out[tag+'_torque']=dot(rot,residual).sum()
        out[tag+'_gradient']=dot(rot,descent).sum()
        arm=stencil(packet,torch.nn.functional.pad(rot,(0,0,0,len(x)-n)))
        for zone,mask in zip(['sphere','floor','internal'],zones):
            out[tag+'_'+zone]=dot(arm,lam)[mask].sum()
            out[tag+'_'+zone+'_normal']=dot(arm,normal*load[:,None])[mask].sum()
            out[tag+'_'+zone+'_load']=load[mask].sum()
    return {k:float(v.detach()) for k,v in out.items()}

if __name__=='__main__':
    rows=[]
    for path in sorted((root/'swap').glob('*.npz')):
        model,k,j=path.stem.split('_')
        row=dict(model=model,frame=int(k),outer=int(j),**score(path))
        rows.append(row)
        if len(rows)%30==1:print(path,row['error'],row['vjp_error'],row['rhs_error'],flush=True)
    assert len(rows)==240
    with (root/'swaps.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
