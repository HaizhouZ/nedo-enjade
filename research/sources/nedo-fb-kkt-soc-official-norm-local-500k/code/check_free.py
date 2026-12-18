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
    mu,bulk,alpha=mat[tri,11],mat[tri,14],mat[tri,15]
    aa,ab,bb=a.square().sum(1),(a*b).sum(1),b.square().sum(1)
    density=.5*mu*(aa+bb-2)+.5*bulk*((j-alpha).square()-(1-alpha).square())
    density+=(bulk*(j-alpha)/(2*j))*(det-1.e-20).clamp_max(0)
    dt=op.free.dt.double()
    p0=op.free.priors[0].reshape(-1,4)[table[tri,5].long()].double()
    metric=(aa-1-p0[:,0]).square()+2*(ab-p0[:,1]).square()+(bb-1-p0[:,2]).square()
    density+=.5*mat[tri,13]/dt*((table[tri,6]&2)!=0)*metric
    i,j,k,l = (x[table[bending,col].long()] for col in range(4))
    n1=torch.linalg.cross(k-i,l-i)
    n2=torch.linalg.cross(l-j,k-j)
    e=l-k
    from enjade.common.fields import Field
    scale=op.s[0,int(op.i[0,Field.length_scale])].double()
    valid=(n1.norm(dim=1)>=1.e-6*scale.square())&(n2.norm(dim=1)>=1.e-6*scale.square())&(e.norm(dim=1)>=1.e-6*scale)
    a,b,e=(torch.nn.functional.normalize(y[valid],dim=1) for y in (n1,n2,e))
    angle=torch.atan2((e*torch.linalg.cross(a,b)).sum(1),(a*b).sum(1))
    bend=bending[valid]
    strain=angle-mat[bend,8]
    prior=op.free.priors[1].reshape(-1,2)[table[bend,5].long()]
    damped=((table[bend,6]&2)!=0)&(prior[:,1].contiguous().view(torch.int32)!=0)
    delta=strain-prior[:,0].double()
    delta=torch.where(delta>torch.pi,delta-2*torch.pi,torch.where(delta< -torch.pi,delta+2*torch.pi,delta))
    hinge=.5*mat[bend,7]*(mat[bend,11]*strain.square()+damped*mat[bend,12]/dt*delta.square())
    inertia=.5*(op.free.mass[:op.n].double()*(x[:op.n]-op.free.target[:op.n].double()).square()).sum()/op.free.dt.double().square()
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
    from enjade.model.data import TransitionPhase
    for bind in owner.states[TransitionPhase.TRIAL_BIND]:
        bind()
    table=op.free.table
    flags=table[:,6].clone()
    nt=op.free.triangles
    for case in ('combined','membrane','hinge'):
        table[:,6].copy_(flags)
        if case!='combined':
            # Isolate shell derivatives from the much larger inertial force.
            op.free.mass[:op.n].zero_()
        if case=='membrane':
            table[nt:,6].zero_()
        elif case=='hinge':
            table[:nt,6].zero_()
            # Exercise an explicit nonflat rest angle and a valid lagged angle.
            table[nt:,8].view(torch.float32).add_(.13)
            op.free.priors[1][...,0].add_(.04)
            op.free.priors[1][...,1].view(torch.int32).fill_(1)
        owner.assembly.prepare_bulk()
        w.local.refresh(w.owners,2)
        total,seed,_,a,b,_=w.local.score(w,w.force())
        x=op.x.detach().double().requires_grad_()
        energy=reference(x,op,owner)
        grad,=torch.autograd.grad(energy,x,create_graph=True)
        merit=.5*grad[:op.n].square().sum()
        vjp,=torch.autograd.grad(merit,x)
        ref=vjp[:op.n].detach()
        torch.testing.assert_close(total.double().squeeze(),merit,rtol=5.e-4,atol=1.e-7)
        relative=(seed[0].double()-ref).norm()/ref.norm()
        direction=torch.zeros_like(x)
        direction[:op.n]=ref/ref.norm()
        def reference_merit(point):
            point=point.detach().requires_grad_()
            g,=torch.autograd.grad(reference(point,op,owner),point)
            return .5*g[:op.n].square().sum()
        h=1.e-7
        slope=(reference_merit(x+h*direction)-reference_merit(x-h*direction))/(2*h)
        actual=(seed[0].double()*direction[:op.n]).sum()
        torch.testing.assert_close(actual,slope,rtol=8.e-4,atol=1.e-7)
        print(case,'force_merit',total.item(),'relative_gradient_error',relative.item(),
              'FD_relative',float((actual-slope).abs()/slope.abs()),flush=True)
        assert relative.item()<8.e-4 and (a+b).item()==0



if __name__=='__main__':
    with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):
        check()
