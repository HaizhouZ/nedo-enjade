from pathlib import Path
import csv
import sys
import numpy as np
import torch
from swap_score import stencil,dot

root=Path('segmented/dyn_grad')
elements=np.load(root/'elements.npz')
count=int(elements['count'])
plan=elements['elements'].view(np.int32)
assert (plan[:,6]==1).all()
n=13005
def material(rows, corners):
    rows=rows[(rows[:,:corners]>=0).all(1)&(rows[:,:corners]<n).all(1)]
    return torch.tensor(rows[:,:corners]).long(),torch.tensor(rows.view(np.float32)).double()

triangles,mem=material(plan[:count],3)
hinges,bend=material(plan[count:],4)
def energy(x):
    p,q,r=x[triangles].unbind(1)
    a=(q-p)*mem[:,7:8]+(r-p)*mem[:,9:10]
    b=(q-p)*mem[:,8:9]+(r-p)*mem[:,10:11]
    area=torch.linalg.cross(a,b).norm(dim=1)
    stretch=mem[:,16]*(mem[:,11]*(dot(a,a)+dot(b,b))+mem[:,14]*(area-mem[:,15]).square())
    i,j,k,l=x[hinges].unbind(1)
    edge=torch.nn.functional.normalize(l-k,dim=1)
    u=torch.linalg.cross(k-i,l-i)
    v=torch.linalg.cross(l-j,k-j)
    angle=torch.atan2(dot(torch.linalg.cross(u,v),edge),dot(u,v))
    bending=bend[:,7]*bend[:,11]*(angle-bend[:,8]).square()
    return .5*(stretch.sum()+bending.sum())

def scatter(packet,force):
    ids=packet[:,:4].contiguous().view(torch.int32).long()
    mask=(ids>=0)&(ids<n)
    contributions=force[:,None,:]*packet[:,4:8,None].double()
    return force.new_zeros((n,3)).index_add(0,ids[mask],contributions[mask])

def pad(x,d):
    return torch.nn.functional.pad(x,(0,0,0,len(d['trial'])-n))

def cosine(a,b):
    return (a*b).sum()/(a.norm()*b.norm()).clamp_min(1e-30)

def analyze(path,check):
    with np.load(path) as source:
        d={k:torch.from_numpy(source[k]) for k in source.files}
    x=d['trial'][:n].double().requires_grad_()
    residual=d['res'].double()
    merit=d['grad'].double()
    inertia=d['mass'].double()*90000
    elastic=torch.autograd.grad(energy(x),x,create_graph=True)[0]
    bulk_error=(elastic+d['inert']-d['bulk']).norm()/d['bulk'].norm()
    bulk=torch.autograd.grad(elastic,x,residual)[0]+inertia*residual
    active=d['same']
    old=d['old'][active]
    post=d['post'][active]
    K=old[:,8:17].double().reshape(-1,3,3).transpose(1,2)
    projected=stencil(post,pad(residual,d))
    pair=(K.transpose(1,2)@projected[:,:,None]).squeeze(2)
    ids=post[:,:4].contiguous().view(torch.int32)
    high=torch.where(post[:,4:8]!=0,ids,-1).amax(1)
    contact=scatter(old,pair)
    dyn=bulk+contact
    rot=torch.stack((-x[:,1],x[:,0],x[:,2]*0),1).detach()
    radial=torch.nn.functional.normalize(torch.stack((x[:,0],x[:,1],x[:,2]*0),1),dim=1).detach()
    delta=d['ref'].double()-x.detach()
    out=dict(bulk_error=bulk_error,force_rms=residual.norm()/n**.5,needed=(delta*inertia*rot).sum(),
             rotation=(-dyn*rot).sum(),radial=(-dyn*radial).sum(),merit_rot=(-merit*rot).sum(),
             merit_rad=(-merit*radial).sum(),cos_merit=cosine(dyn,merit),cos_pcg=cosine(-dyn,delta),
             cos_force=cosine(dyn,residual),bulk_rot=(-bulk*rot).sum(),
             dyn_norm=dyn.norm(),bulk_norm=bulk.norm(),contact_norm=contact.norm())
    for name,mask in [('floor',high>=n+2562),('sphere',(high>=n)&(high<n+2562)),('inner',high<n)]:
        out[name+'_rot']=(-scatter(old[mask],pair[mask])*rot).sum()
    if check:
        for name,direction in [('rot',rot),('merit',merit),('dyn',dyn)]:
            u=direction/direction.norm(dim=1).max()
            def loss(t):
                y=(x.detach()+t*u).requires_grad_()
                shell=torch.autograd.grad(energy(y),y)[0]
                change=(K@stencil(old,pad(t*u,d))[:,:,None]).squeeze(-1)
                r=residual+t*inertia*u+shell-elastic.detach()+scatter(post,change)
                return .5*r.square().sum()
            fd=(loss(1e-7)-loss(-1e-7))/2e-7
            expected=(dyn*u).sum()
            out['fd_'+name]=(fd-expected).abs()/expected.abs().clamp_min(1e-12)
    torch.save(dyn.float(),path.with_suffix('.pt'))
    return {key:float(val.detach()) for key,val in out.items()}

if __name__=='__main__':
    paths=sorted(root.glob('clip_*.npz'))+sorted(root.glob('linear_*.npz'))
    with open('segmented/dynamics_grad.csv','w') as f:
        for i,path in enumerate(paths):
            model,k,j=path.stem.split('_')
            row=dict(model=model,frame=k,outer=j,**analyze(path,int(k) in (805,855,905,955,995) and int(j) in (10,12,15)))
            if not i:
                writer=csv.DictWriter(f,fieldnames=row)
                writer.writeheader()
                print(row,flush=True)
            writer.writerow(row)
            if i%30==0:f.flush()
