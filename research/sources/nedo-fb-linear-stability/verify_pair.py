import torch,math
from training.nedo_fb.model import RegularizedBranch,JointBranch
from training.nedo_fb.protocol import config
for arm in ('penalty','joint','half','both'):
    assert config(arm).retention==(.5 if arm in ('half','both') else 1.) and config(arm).metadata()['direction_reg_rms']==.2
    for n in (1089,23059):
        ru=.2*math.sqrt(3*n);rz=1.25
        u,z=[torch.randn((8,k,3),dtype=torch.float64,device='cuda',requires_grad=True) for k in [n,1]]
        force=torch.randn_like(u);force[0]=0
        if arm in ('joint','both'):a,b=JointBranch.apply(u,z,ru,rz)
        else:a,b=RegularizedBranch.apply(u,ru),RegularizedBranch.apply(z,rz)
        y=a*b.exp()
        assert torch.equal(y,u*z.exp())
        gu,gz=torch.autograd.grad(y,(u,z),force)
        x=force*z.exp();l=(x*u).sum(1,True)
        def size(x):return x.norm(dim=(1,2),keepdim=True)
        nu,nz=size(x),size(l)
        if arm in ('joint','both'):nu=nz=(nu.square()+nz.square()).sqrt()
        for g,q,m,t,r in [(gu,x,nu,u,ru),(gz,l,nz,z,rz)]:
            ref=torch.where(m>0,q/m+t/r,0.)
            torch.testing.assert_close(g,ref,atol=2.e-12,rtol=1.e-10)
        if arm in ('joint','both'):
            err=(gz[1:]-z[1:]/rz-((gu[1:]-u[1:]/ru)*u[1:]).sum(1,True)).abs().max()
            assert err<1e-10
        print('PASS',arm,n)
