import torch,triton
import triton.language as tl
from soc import merit
@triton.jit
def kernel(X,Y,N:tl.constexpr):
    i=tl.program_id(0)*128+tl.arange(0,128)
    a=merit(tl.load(X+i),tl.load(X+i+N),tl.load(X+i+2*N),tl.load(X+i+3*N),tl.load(X+i+4*N),tl.load(X+i+5*N),tl.load(X+i+6*N),tl.load(X+i+7*N),tl.load(X+i+8*N),tl.load(X+i+9*N))
    for j in tl.static_range(8):
        tl.store(Y+i+j*N,a[j])
def check():
    torch.manual_seed(370)
    N=4096
    X=torch.randn(10,N,device='cuda')
    X[:3]*=1.e-4
    X[3:]=X[3:].abs()+.05
    X[4:6]*=.2
    X[6]*=1.e-4;X[7]*=.1;X[8]*=1.e-5;X[9,:512]=0
    Y=torch.empty_like(X[:8])
    kernel[(N//128,)](X,Y,N)
    V=X.double().requires_grad_()
    g,x,y,L,u,v,c,q,w,mu=V
    m=torch.where(mu>0,mu,1.)
    a=torch.stack([L,torch.where(mu>0,u/m,0.),torch.where(mu>0,v/m,0.)])*c.sqrt()
    b=torch.stack([g+torch.minimum(w,q*c*L)+mu*torch.hypot(x,y),mu*x,mu*y])/c.sqrt()
    z=(a*a+b*b).sum(0)
    t=2*(a[0]*a[1:]+b[0]*b[1:])
    r=t.norm(dim=0)
    s=((z+r).sqrt()+(z-r).sqrt())/2
    root=torch.cat((s[None],t/(2*s)))
    value=.5*((root-a-b).square().sum(0)+torch.where(mu>0,0.,c*(u*u+v*v)))
    grad=torch.autograd.grad(value.sum(),V)[0][:6]
    ref=torch.cat((grad,value[None]))
    test=torch.cat((Y[:6],Y[6:].sum(0,keepdim=True)))
    rel=(test-ref).norm(dim=1)/ref.norm(dim=1)
    print('Triton vs float64 autograd per component',rel.tolist(),flush=True)
    assert rel.max()<2.e-4
if __name__=='__main__':check()
