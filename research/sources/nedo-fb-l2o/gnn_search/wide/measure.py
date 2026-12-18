"""CPU forward differences on fixed weights. No optimizer, unrolled dynamics or teacher."""
import math
import torch
from network import WideGNN, Spec

def graph(n,prob,gen,dtype):
    A=torch.triu(torch.rand(n,n,generator=gen)<prob,1).to(dtype)
    A=A+A.T
    idx=torch.arange(n-1)
    A[idx,idx+1]=1;A[idx+1,idx]=1
    deg=A.sum(1).rsqrt()
    return A*deg[:,None]*deg

def inputs(seed,n,dtype,case,uniform=False):
    rng=torch.Generator().manual_seed(seed)
    def rand():return torch.randn(1,n,3,generator=rng,dtype=dtype)
    P=graph(n,3/n,rng,dtype)
    x,h,s=rand(),rand(),rand()
    if case=='cold':h=h*0;s=s*0
    if case=='aligned':h=x;s=-.25*x
    if case=='wide':h=h*1000;s=s/1000
    q=torch.ones_like(x)/3 if uniform else torch.softmax(1.4*rand(),-1)
    return dict(gradient=-x,q=q,history=torch.cat([h,s],-1),P=P)
def call(net,a,**kw):return net(**dict(a,**kw))

def describe(mat):
    # rows = common perturbations of the shared parameters; columns = observed vector components
    gram=mat.double()@mat.double().T
    lam=torch.linalg.eigvalsh(gram).clamp_min(0)
    p=lam/lam.sum().clamp_min(1e-40)
    return dict(rank=int((lam>1.e-8*lam[-1]).sum()),entropy=math.exp(float(-torch.special.xlogy(p,p).sum())),
        pr=float(1/p.square().sum().clamp_min(1e-40)),response=float((lam.sum()/len(lam)).sqrt()),
        weak=float(lam[0]/lam[-1].clamp_min(1.e-40)))

def tangent(net,draws,seed,eps):
    """Generate perturbations tangent to each pair's sphere. Same directions on all graphs."""
    gen=torch.Generator().manual_seed(seed+81224)
    result=[]
    for a in net.matrices:
        z=a.reshape(2,-1,a.shape[1])
        d=torch.randn(draws,*z.shape,generator=gen,dtype=a.dtype)
        d=d-(d*z).sum((1,3),keepdim=True)*z
        d=d/d.square().sum((1,3),keepdim=True).sqrt()
        wp=z+eps*d
        wm=z-eps*d
        result.append((torch.cat((wp,wm),0)/math.sqrt(1+eps**2)).reshape(2*draws,*a.shape))
    a=net.readout
    d=torch.randn(draws,*a.shape,generator=gen,dtype=a.dtype)/math.sqrt(a.numel())
    result.append(torch.cat([a+eps*d,a-eps*d],0))
    return result
def sketch(net,seed,problems,count=24,chunk=8,eps=1e-4):
    outputs=[]
    for i in range(0,count,chunk):
        k=min(chunk,count-i)
        W=tangent(net,k,seed+i,eps)
        out=[]
        for args in problems:
            data={name:v if name=='P' else v.expand(2*k,-1,-1) for name,v in args.items()}
            dy=net(**data,weights=W)
            D=(dy[:k]-dy[k:])/(2*eps)
            out.append(D.flatten(1)/args['gradient'].norm())
        outputs.append(torch.cat(out,1)/math.sqrt(len(problems)))
    return torch.cat(outputs,0)

def star(net,dtype):
    P=torch.tensor([[0,1,1],[1,0,0],[1,0,0]],dtype=dtype)/math.sqrt(2.)
    x=torch.eye(3,dtype=dtype)
    x=torch.stack([torch.stack([x[0],x[i],-x[i]]) for i in (0,1)])
    out=net(gradient=-x,history=net.initial_history(x),q=torch.ones_like(x)/3,P=P)
    return float((out[0,0]-out[1,0]).norm())

def checks(net,seed,dtype):
    n=29
    a=inputs(seed+110,n,dtype,'random')
    x=-a['gradient']
    q=a['q']
    P=a['P']
    h,s=a['history'].chunk(2,-1)
    y=net(**a)
    O=torch.linalg.qr(x[0,:3])[0]
    p=torch.arange(n-1,-1,-1)
    err=lambda u,v:float((u-v).norm()/v.norm().clamp_min(1e-25))
    L,M=1e-3,1e3
    equiv=max(err(call(net,a,gradient=-x@O,history=torch.cat((h@O,s@O),-1)),y@O),
              err(call(net,a,P=P[p][:,p],gradient=-x[:,p],q=q[:,p],history=a['history'][:,p]),y[:,p]),
              err(call(net,a,gradient=-x*M/L,history=torch.cat((h*M/L,s*L),-1),q=q*M/L**2),y*L),
              err(call(net,a,gradient=-x*2,history=a['history']*2),2*y))
    cold=torch.zeros_like(a['history'])
    base=call(net,a,history=cold)
    abs_err=err(call(net,a,gradient=-2*x,history=cold),2*base)
    zero=float(call(net,a,gradient=0*x).norm())
    warm=float((call(net,a,gradient=-2*x)-y).norm()/x.norm())
    old=call(net,a,history=torch.cat((-h,s),-1))
    step=call(net,a,history=torch.cat((h,-s),-1))
    force_effect=float((old-y).norm()/x.norm())
    step_effect=float((step-y).norm()/x.norm())
    # Change load and history jointly vs separately. This vanishes on an affine map.
    yx=call(net,a,gradient=-x-s)
    interaction=float((call(net,a,gradient=-x-s,history=torch.cat((-h,s),-1))-old-yx+y).norm()/x.norm())
    # At fixed q and history, require nonlinear response to spatial superposition.
    spatial=float((call(net,a,gradient=-(x+h),history=cold)-base-call(net,a,gradient=-h,history=cold)).norm()/(x+h).norm())
    # Inject a contrast only two hops from the receiver.
    mask=((P@P)>0)&(P==0)&~torch.eye(n,dtype=torch.bool)
    far=0.
    for j in range(3):
        change=x*0;change[:,j]=s[:,j]
        dy=call(net,a,gradient=-x-change)-y
        far=max(far,float(dy[:,mask[j]].norm()/change.norm()))
    ratio=float(y.norm()/x.norm())
    # Hold history fixed. Perturb current load across multiple scales.
    gl=[]
    for i in range(6):
        u=torch.roll(s,i,1)
        z=10.**(-5+i)
        gl.append(float((call(net,a,gradient=-x-z*u)-y).norm()/(u.norm()*z)))
    path=P.new_zeros((5,5))
    path[0,1]=path[3,4]=2**(-.5)
    path[1,2]=path[2,3]=.5
    path=path+path.T
    pulse=x.new_zeros((1,5,3));pulse[0,0,0]=1
    d=net(gradient=-pulse,q=torch.ones_like(pulse)/3,history=net.initial_history(pulse),P=path)
    return dict(pulse=float(d[0,2].norm()),equiv=equiv,zero=zero,cold_err=abs_err,cold_gain=float(base.norm()/x.norm()),warm=warm,
                force=force_effect,step=step_effect,star=star(net,dtype),interaction=interaction,spatial=spatial,
                far=far,magnitude=ratio,min_gain=min(gl),max_gain=max(gl))
@torch.no_grad()
def evaluate(cfg,seeds=(76,417),width=20):
    dtype=torch.float64
    reports=[]
    for seed in seeds:
        torch.manual_seed(seed)
        net=WideGNN(Spec(**cfg)).double().eval()
        net.retract_()
        r=checks(net,seed,dtype)
        suite=[inputs(seed+u,19,dtype,case) for u,case in enumerate(['cold','random','aligned'])]
        J=sketch(net,seed,suite,width,chunk=5)
        reports.append(dict(**r,**describe(J)))
    params=sum(a.numel() for a in net.parameters())
    return dict(params=params,runs=reports)
