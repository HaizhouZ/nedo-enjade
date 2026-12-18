"""Run with TRITON_INTERPRET=1 on CPU. Test cone elimination and complete local VJP."""
import torch,triton
import triton.language as tl
from soc import point
@triton.jit
def test(X,Y,N:tl.constexpr):
    i=tl.arange(0,N)
    g=tl.load(X+i)
    u=tl.load(X+i+N)
    v=tl.load(X+i+2*N)
    h=(tl.load(X+i+3*N),tl.load(X+i+4*N),tl.load(X+i+5*N))
    c=tl.load(X+i+6*N)
    q=tl.load(X+i+7*N)
    w=tl.load(X+i+8*N)
    mu=tl.load(X+i+9*N)
    z=(tl.load(X+i+10*N),tl.load(X+i+11*N),tl.load(X+i+12*N))
    n=(g*0.+1.,g*0.,g*0.)
    a=point(n,(g,u,v),g,h,c,q,w,mu,z,False)
    b,d,f0,f1=point(n,(g,u,v),g,h,c,q,w,mu,z,True)
    for j in tl.static_range(3):
        tl.store(Y+i+j*N,a[j])
        tl.store(Y+i+(j+3)*N,b[j])
        tl.store(Y+i+(j+6)*N,d[j])
    tl.store(Y+i+9*N,f0+f1)
def check():
    torch.set_num_threads(2);torch.manual_seed(317)
    N=2048
    X=torch.randn(13,N)
    X[:6]*=1.e-4;X[6:10]=X[6:10].abs()+.1
    X[6]*=1.e-4;X[7]*=.1;X[8]*=1.e-5;X[9,:256]=0;X[10:]*=1.e-4
    Y=torch.zeros(10,N)
    test[(1,)](X,Y,N)
    a=X.double().requires_grad_()
    g,x,y,h0,h1,h2,c,q,w,m=a[:10]
    speed=torch.hypot(x,y)
    b=h0-g-m*speed
    t=torch.stack([h1-x,h2-y])
    r=t.norm(dim=0)
    def root(d,k):
        return torch.maximum(d/(k+q*c),(d-w)/k).relu()
    L=root(b,c)
    L=torch.where(r>m*c*L,root(b+m*r,c*(1+m*m)),L)
    T=t*torch.minimum(1/c,m*L/r)
    F=torch.cat([L[None],T])
    A=torch.cat([L[None],T/torch.where(m>0,m,1.)])*c.sqrt()
    B=torch.stack([g+torch.minimum(w,q*c*L)+m*speed,m*x,m*y])/c.sqrt()
    d=(A*A+B*B).sum(0)
    v=2*(A[0]*A[1:]+B[0]*B[1:])
    l=v.norm(dim=0)
    s=((d+l).sqrt()+(d-l).clamp_min(1.e-30).sqrt())/2
    nr=torch.cat([s[None],v/(2*s.clamp_min(1.e-20))])
    E=.5*(nr-A-B).square().sum(0)
    grad=torch.autograd.grad((E-(F*a[10:]).sum(0)).sum(),a)[0][:6]
    ref=torch.cat([F,grad,E[None]])
    rel=(Y-ref).norm(dim=1)/ref.norm(dim=1)
    print('force, 6 derivatives, energy rel L2',rel.tolist())
    assert rel.max()<1.e-4
if __name__=='__main__':check()
