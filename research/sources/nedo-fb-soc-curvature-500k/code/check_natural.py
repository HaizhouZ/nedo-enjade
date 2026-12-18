"""Runtime checks supplement the real-arithmetic theorem in Natural.lean."""
from dataclasses import asdict
import os
from pathlib import Path
import torch
import fb
from contact_fixture import fixture
from soc import natural_increment
from training.enjade_matrix import apply_cloth_matrix_views

def branch(channel, slip):
    op,w,operator=fixture(channel)
    w.stage=lambda fn: fn(0)
    start=op.x.clone()
    start[0,1]=slip
    incoming=start.new_tensor([.9,-.12,.02])
    d=start.new_tensor([[.013,-.007,.019],[0.,0.,0.]])
    A=d.new_tensor([[3.,.8,-.1],[.8,2.,.5],[-.1,.5,4.]])
    b=d.new_tensor([.2,-.35,.07])
    def trial(v, freeze=False):
        op.x.copy_(start)
        op.inputs[3][:3].copy_(incoming)
        op.plane[2][0,0,:3].copy_(incoming)
        op.apply(op.g,v,1)
        op.x.add_(v)
        op.apply(op.g,op.x,2)
        if freeze:
            op.old[:,8:17].zero_()
            op.po[:,3:].zero_()
        q, r=natural_increment(v[:1],v[:1]@A,b)
        operator.frozen={0:(q,r,v.new_ones(1,dtype=torch.int32))}
        total,g,_,a,beta,_=operator.score(w,None)
        return total.item(),g[0,0].clone(),(a+beta).item()
    val,g,soc=trial(d)
    fd=torch.empty_like(g)
    for j in range(3):
        h=torch.zeros_like(d);h[0,j]=1e-4
        fd[j]=(trial(d+h)[0]-trial(d-h)[0])/(2e-4)
    delta=(trial(d,True)[1]-g).norm().item()
    rel=(fd-g).norm().item()/g.norm().item()
    print(channel,slip,'SOC',soc,'whole_loss_fd_rel',rel,'recovery_vjp',delta,flush=True)
    assert rel<2e-3 and delta>1e-5

def real_world():
    cfg=fb.load_train_config(Path(os.environ['O'])/'train.yaml')
    root=Path(os.environ['NEDO_DATASET'])
    sampler=fb.RecordedRolloutSampler([root/s for s in (root/'recorded_roots.txt').read_text().splitlines()],split='train',seed=317,online_physics=True,quadratic=True)
    sampler.area=fb.Area()
    with sampler.area:
        samples=sampler.sample_batch('moving_support_2_layers',batch_size=1,max_attempts=32)
        w=fb.WorldBatch(samples,fb.runner.LearnedOptimizer(**asdict(cfg.network)).cuda(),1)
    w.prepare([0],[0])
    o=w.owners[0];op=w.local.contacts[o]
    torch.manual_seed(317)
    u,v=[torch.zeros_like(op.x) for _ in range(2)]
    b=w.force()[0].clone()
    for z in (u,v):
        z[:w.n].normal_().mul_(1e-4)
    w.local.before_trial(w,u[None])
    q,r,enabled=w.local.frozen[o]
    assert enabled.item() and torch.equal(w.force()[0],b)
    def action(z):
        from curvature import add_action
        ad=apply_cloth_matrix_views(w.local.views[o], z, enabled)
        return add_action(op,z,ad,enabled)[:w.n].double()
    au,av=action(u),action(v)
    ud,vd=u[:w.n].double(),v[:w.n].double()
    def dot(x,y):return (x*y).sum()
    uv,vu=dot(ud,av),dot(vd,au)
    sym=float(abs(uv-vu)/(abs(uv)+abs(vu)).clamp_min(1e-20))
    assert dot(ud,au)>0 and dot(vd,av)>0
    def scalar(z):return dot(z[:w.n].double(),action(z)*.5-b.double())
    h=.05
    slope=(scalar(u+h*v)-scalar(u-h*v))/(2*h)
    error=float(abs(slope-dot(r.double(),vd))/abs(slope).clamp_min(1e-15))
    torch.testing.assert_close(q.double(),scalar(u),rtol=3e-6,atol=1e-8)
    print('assembled',w.n,'vertices','symmetry_rel',sym,'Schur_fd_rel',error,flush=True)
    assert sym < 1e-4 and error < 1e-3

if __name__=='__main__':
    with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):
        for channel in ('mesh','plane'):
            for slip in (.03,.28):branch(channel,slip)
        real_world()
