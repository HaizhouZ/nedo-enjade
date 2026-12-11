"""Compare the production, contact-free displacement seed with a float64 energy derivative."""
import os
from dataclasses import asdict
from pathlib import Path

import fb
import torch


def reference(x, op, owner):
    p = owner.assembly.local.plan
    table = torch.from_dlpack(p.elements).view(torch.int32)
    mat = table.view(torch.float32).double()
    def active(section):
        return section[((table[section,6] & 1).bool()) & (table[section,0] >= 0) & (table[section,1] >= 0)]
    ids = torch.arange(len(table),device=x.device)
    tri = active(ids[:p.tri_count])
    bending = active(ids[p.tri_count:])
    ijk = table[tri,:3].long()
    u,v = (x[ijk[:,k]]-x[ijk[:,0]] for k in (1,2))
    a=u*mat[tri,7,None]+v*mat[tri,9,None]
    b=u*mat[tri,8,None]+v*mat[tri,10,None]
    det=torch.linalg.cross(a,b).square().sum(1)
    j=det.clamp_min(1.e-20).sqrt()
    mu,bulk=mat[tri,11],mat[tri,14]
    density=.5*mu*(a.square().sum(1)+b.square().sum(1)-2*j)+.5*bulk*(j-1).square()
    density+=((bulk*(1e-10-1)-mu)/2e-10)*(det-1.e-20).clamp_max(0)
    i,j,k,l = (x[table[bending,col].long()] for col in range(4))
    n1=torch.linalg.cross(k-i,l-i)
    n2=torch.linalg.cross(l-j,k-j)
    e=l-k
    valid=(n1.norm(dim=1)>=1.e-6)&(n2.norm(dim=1)>=1.e-6)&(e.norm(dim=1)>=1.e-6)
    a,b,e=(torch.nn.functional.normalize(y[valid],dim=1) for y in (n1,n2,e))
    angle=torch.atan2((e*torch.linalg.cross(a,b)).sum(1),(a*b).sum(1))
    hinge=.5*(mat[bending,7]*mat[bending,11])[valid]*angle.square()
    inertia=.5*(op.free.mass.double()*(x[:op.n]-op.free.target.double()).square()).sum()/op.free.dt.double().square()
    return inertia.squeeze()+hinge.sum()+(mat[tri,16]*density).sum()


def check():
    cfg=fb.load_train_config(Path(os.environ['O'])/'train.yaml')
    root=Path(os.environ['NEDO_DATASET'])
    sampler=fb.RecordedRolloutSampler([root/s for s in (root/'recorded_roots.txt').read_text().splitlines()],
                                      split='train',seed=317,online_physics=True)
    sampler.area=fb.Area()
    with sampler.area:
        samples=sampler.sample_batch('moving_support_2_layers',batch_size=1,max_attempts=32)
        w=fb.WorldBatch(samples,fb.runner.LearnedOptimizer(**asdict(cfg.network)).cuda(),1)
    w.prepare([0],[0])
    owner,op=next(iter(w.local.contacts.items()))
    # Disable both contact channels on this throwaway world. Exercise the real
    # refresh and score calls at a deformed state with a nonzero inertia term.
    op.inputs[5].zero_()
    op.plane[3].zero_()
    torch.manual_seed(317)
    op.x[:op.n].add_(torch.randn_like(op.x[:op.n])*1.e-4)
    w.local.refresh(w.owners,2)
    total,seed,_,a,b,_=w.local.score(w,w.force())
    x=op.x.detach().double().requires_grad_()
    energy=reference(x,op,owner)
    grad,=torch.autograd.grad(energy,x)
    relative=(seed[0].double()-grad[:op.n]).norm()/grad[:op.n].norm()
    print('vertices',op.n,'energy_J',energy.item(),'production_J',total.item(),
          'relative_gradient_error',relative.item(),'SOC_J',(a+b).item(),flush=True)
    torch.testing.assert_close(total.double().squeeze(),energy,rtol=3.e-4,atol=1.e-7)
    assert relative.item()<5.e-4 and (a+b).item()==0


if __name__=='__main__':
    with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):
        check()
