import torch,triton
import triton.language as tl
from soc import linearize
from verify import check
@triton.jit
def test(X,Y,N:tl.constexpr):
    i=tl.program_id(0)*128+tl.arange(0,128)
    f,p,q,r=linearize(tl.load(X+i),tl.load(X+i+N),tl.load(X+i+2*N),tl.load(X+i+3*N),tl.load(X+i+4*N),tl.load(X+i+5*N),tl.load(X+i+6*N),tl.load(X+i+7*N),tl.load(X+i+8*N),tl.load(X+i+9*N))
    for j in tl.static_range(3):
        tl.store(Y+i+j*N,f[j])
        tl.store(Y+i+(j+3)*N,p[j])
        tl.store(Y+i+(j+6)*N,q[j])
        tl.store(Y+i+(j+9)*N,r[j])
def residual(lam,x,params):
    L,U,V,c,q,w,m=params
    a=torch.stack([c*lam[0],c*lam[1]/m,c*lam[2]/m])
    old=torch.stack([c*L,c*U/m,c*V/m])
    b=torch.stack([x[0]+torch.minimum(q*a[0],w)+m*x[1:].norm(),m*x[1],m*x[2]])+q*(a-old)
    z=a@a+b@b
    t=2*(a[0]*a[1:]+b[0]*b[1:])
    s=.5*((z+t.norm()).sqrt()+(z-t.norm()).clamp_min(0.).sqrt())
    return torch.cat((s[None],t/(2*s)))-a-b
def run(X):
    N=X.shape[1]
    Y=X.new_empty((12,N))
    test[(N//128,)](X,Y,N)
    return Y[:3].T.double(),Y[3:].T.reshape(-1,3,3).transpose(-1,-2).double()
def main():
    torch.manual_seed(317);torch.set_num_threads(2)
    N=4096
    X=torch.randn(10,N,device='cuda')
    X[0]*=.0003;X[1:3]*=.0001
    X[3]=X[3].abs()*4
    X[6]=1.e-4*(.1+X[6].abs());X[7]=.006+.014*X[7].sigmoid()
    X[8]=.00003+.0001*X[8].abs();X[9]=.12+.9*X[9].sigmoid()
    X[4:6]*=(.5*X[3]*X[9]/X[4:6].norm(dim=0))
    X[1:3,::3]*=.002
    f,K=run(X)
    x=X[:3].T.double();p=X[3:].T.double()
    phi=torch.vmap(residual)(f,x,p)
    print('regularized SOC-FB max absolute residual (m)',phi.abs().max().item())
    assert phi.abs().max()<1e-8
    C,G=torch.vmap(torch.func.jacrev(residual,argnums=(0,1)))(f,x,p)
    kr=torch.linalg.solve(C,G)
    err=(kr-K).norm()/kr.norm()
    print('implicit tangent error',err.item())
    assert err<2e-4
    pos=f[:,0]>1.e-6
    sliding=f[:,1:].norm(dim=1)>.99999*p[:,6]*f[:,0]
    hard=p[:,3]*p[:,4]*f[:,0]>=p[:,5]
    print('separated,stick,slide,hard',[(~pos).sum().item(),(pos&~sliding).sum().item(),(pos&sliding).sum().item(),hard.sum().item()])
    pick=torch.cat([torch.where(mask)[0][:3] for mask in (~pos,pos&~sliding,pos&sliding,hard)])
    A=torch.randn(11,11,device='cuda',dtype=torch.double);A=A.T@A+1.e4*torch.eye(11,device='cuda')
    J=torch.randn(3*len(pick),11,device='cuda',dtype=torch.double)
    c=torch.block_diag(*C[pick]);g=torch.block_diag(*G[pick]);k=torch.block_diag(*K[pick])
    F=f[pick].flatten()
    b=torch.randn(11,device='cuda',dtype=torch.double)
    B=torch.cat((torch.cat((A,-J.T),1),torch.cat((g@J,c),1)),0)
    full=torch.linalg.solve(B,torch.cat([b,c@F]))
    d=torch.linalg.solve(A+J.T@k@J,b+J.T@F)
    sol=torch.cat([d,F-k@J@d])
    print('coupled vs condensed primal and dual rel L2',*[float((a-b).norm()/b.norm()) for a,b in [(sol[:11],full[:11]),(sol[11:],full[11:])]])
    assert (sol-full).norm()<1e-4*full.norm()
    moved=X.clone();moved[0]*=-1.;moved[1:3]*=-.2
    actual,_=run(moved)
    external=f-(K@(moved[:3].T.double()-x).unsqueeze(-1)).squeeze(-1)
    switched=pos!=(actual[:,0]>1.e-6)
    newphi=torch.vmap(residual)(actual,moved[:3].T.double(),p)
    print('crossed activation',switched.sum().item(),'new residual max',newphi.abs().max().item(),'old affine error N',float((external-actual)[switched].abs().max()))
    assert switched.sum()>100 and newphi.abs().max()<1e-8
    X[9]=0;X[4:6]=0
    f,K=run(X)
    assert torch.isfinite(K).all() and (f[:,1:]==0).all()
    check()
if __name__=='__main__':main()
