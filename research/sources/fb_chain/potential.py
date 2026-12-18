"""Scalar local FB potential, differentiated before lowering to a pointwise Triton function."""
import torch
from torch import where as sel
def pos(x):return sel(x>0,x,0.)
def safe(x):return sel(x>1e-20,x,1e-20)
def norm(x,y):return torch.sqrt(safe(x*x+y*y))
def response(g,x,y,L,u,v,c,cx,cy,q,w,mu,eta,slip):
    rho=q*c
    shift=sel(rho*L<w,rho*L,w)
    a,b=g+shift,c*L
    r=norm(a,b)
    A=sel(a>0,(b/r)*(b/sel(a>0,r+a,1.)),1-a/r)
    B=(a/r)*(a/safe(r+b))
    A=sel(a*a+b*b>1e-20,A,0.)
    B=sel(a*a+b*b>1e-20,B,1.)
    D=safe(c*((1+q)*B+q*A*A))
    phi=sel(a>0,-2*b*a/sel(a>0,r+a+b,1.),a*(a/safe(r+b)-1))
    cap=w/safe(rho)
    z=phi+A*shift
    hard=(w<=0)|(z-D*(cap-L)>=A*w)
    p=L+sel(hard,(z-A*w)/D,(z-A*rho*L)/(D+A*rho))
    k=sel(hard,A/D,A/(D+A*rho))
    other=sel(hard,A/(D+A*rho),A/D)
    damp=sel((p>0)&(slip<0),eta,0.)
    radius=mu*L
    active=radius>0
    length=norm(u,v)
    scale=sel(length>radius,radius/length,1.)
    u,v=u*scale,v*scale
    length=sel(length>radius,radius,length)
    a=norm(x,y)
    s=.5*(cx+cy);b=s*(radius-length)
    root=norm(a,b)
    h=a*a/safe(root+b)
    den=s*length+b*2*a/safe(a+b+root)
    num=s*h
    def tan(t,z,C):
        m=sel(active,safe((1+q)*num+q*C*den),1.)
        return sel(active,t-(den*z+num*t)/m,0.),sel(active,den/m,0.)
    fx,kx=tan(u,x,cx);fy,ky=tan(v,y,cy)
    return p-damp*slip,fx,fy,k+damp,kx,ky,p,k,other,cap,hard

def work(d,x,y,L,u,v,g0,x0,y0,c,cx,cy,q,w,mu,eta,slip0):
    f,fx,fy,K,kx,ky,p,k,other,cap,hard=response(g0+d,x0+x,y0+y,L,u,v,c,cx,cy,q,w,mu,eta,slip0+d)
    # Reverse the post-eval local spring to the old position. Split at the compliant cap.
    cross=(w>0)&(k>0)&sel(hard,p+k*d<cap,p+k*d>cap)
    extra=sel(cross,d-(cap-p)/sel(cross,k,1.),0.)
    val=-(f*d+fx*x+fy*y)-.5*(K*d*d+kx*x*x+ky*y*y+(other-k)*extra*extra)
    return val.sum(),(val,f,fx,fy,K,kx,ky)

def lower():
    from torch.fx.experimental.proxy_tensor import make_fx
    names='d x y L u v g0 x0 y0 c cx cy q w mu eta slip0'.split()
    fn=torch.func.grad(work,argnums=tuple(range(6)),has_aux=True)
    graph=make_fx(fn)(*[torch.ones(3,dtype=torch.float64) for k in names]).graph
    print(set(str(n.target) for n in graph.nodes if n.op=='call_function'))
    lines=['import triton','import triton.language as tl','','@triton.jit','def local('+','.join(names)+'):']
    op={'add':'+','sub':'-','rsub':'-','mul':'*','div':'/','gt':'>','ge':'>=','lt':'<','le':'<=','bitwise_and':'&','bitwise_or':'|'}
    reg={};it=iter(names)
    for i,node in enumerate(graph.nodes):
        def ref(a):return reg[a] if a in reg else repr(a)
        if node.op=='placeholder':reg[node]=next(it);continue
        if node.op=='output':
            grad,aux=node.args[0]
            lines.append('    return '+','.join(ref(a) for a in (*grad,*aux)));break
        fn=str(node.target).split('.')[1]
        if fn in ('ones_like','expand'):reg[node]='1.0';continue
        if fn in ('zeros_like','zeros'):reg[node]='0.0';continue
        if fn=='sum':continue
        if fn in ('scalar_tensor','detach','alias','clone','_to_copy'):reg[node]=ref(node.args[0]);continue
        a=[ref(z) for z in node.args]
        if fn in op:
            if fn=='rsub':a.reverse()
            expr=' '+op[fn]+' ';expr=expr.join(a)
        elif fn in ('where','sqrt'):expr='tl.'+fn+'('+','.join(a)+')'
        elif fn=='neg':expr='-'+a[0]
        elif fn=='reciprocal':expr='1.0/'+a[0]
        else:raise ValueError(node)
        reg[node]=f'r{i}';lines.append(f'    r{i} = '+expr)
    open('local_generated.py','w').write('\n'.join(lines)+'\n')
if __name__=='__main__':lower()
