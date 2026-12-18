import torch,triton
import triton.language as tl

@triton.jit
def _dw(A,G,Y,E,F:tl.constexpr,C:tl.constexpr,S:tl.constexpr,L:tl.constexpr,BC:tl.constexpr,BK:tl.constexpr):
    b=tl.program_id(0)
    k0=tl.program_id(1)
    f=tl.arange(0,L)
    c=tl.program_id(2)*BC+tl.arange(0,BC)
    a=tl.zeros((L,BC),tl.float32)
    for k1 in range(k0*BK,E,S*BK):
        k=k1+tl.arange(0,BK)
        x=tl.load(A+(b*E+k[:,None])*F+f[None,:],(k[:,None]<E)&(f[None,:]<F),0.)
        g=tl.load(G+(b*E+k[:,None])*C+c[None,:],(k[:,None]<E)&(c[None,:]<C),0.)
        a=tl.dot(tl.trans(x),g,a)
    tl.store(Y+((b*S+k0)*F+f[:,None])*C+c[None,:],a,(c[None,:]<C)&(f[:,None]<F))
def wgrad(x,g):
    if x.size(-1)>24 and g.size(-1)>24:return dense_dw(x,g)
    flip=x.size(-1)>24
    if flip:x,g=g,x
    b,e,f=x.shape
    c=g.size(-1)
    s=12 if e<=10000 else 32
    y=x.new_empty((b,s,f,c),dtype=torch.float32)
    _dw[(b,s,triton.cdiv(c,64))](x,g,y,e,f,c,s,triton.next_power_of_2(max(16,f)),64,64,num_warps=2,num_stages=3)
    out=y.sum(1)
    return out.mT if flip else out
@triton.jit
def _dense_dw(A,G,Y,E,F:tl.constexpr,C:tl.constexpr,BL:tl.constexpr,BK:tl.constexpr):
    b=tl.program_id(0)
    f=tl.program_id(1)*BL+tl.arange(0,BL)
    c=tl.program_id(2)*BL+tl.arange(0,BL)
    acc=tl.zeros((BL,BL),tl.float32)
    for j in range(0,E,BK):
        k=j+tl.arange(0,BK)
        x=tl.load(A+(b*E+k[:,None])*F+f[None,:],k[:,None]<E,0.)
        g=tl.load(G+(b*E+k[:,None])*C+c[None,:],(k[:,None]<E)&(c[None,:]<C),0.)
        acc=tl.dot(tl.trans(x),g,acc)
    tl.store(Y+(b*F+f[:,None])*C+c[None,:],acc,c[None,:]<C)
def dense_dw(x,g):
    b,e,f=x.shape
    c=g.size(-1)
    assert f==384
    y=x.new_empty((b,f,c),dtype=torch.float32)
    _dense_dw[(b,f//64,triton.cdiv(c,64))](x,g,y,e,f,c,64,32,num_warps=4,num_stages=3)
    return y
@triton.jit
def _peak(A,SRC,PTR,T,N,E,K:tl.constexpr,BS:tl.constexpr):
    b=tl.program_id(1)
    i=tl.program_id(0)*BS+tl.arange(0,BS)
    k=tl.arange(0,K)
    start=tl.load(PTR+i,i<N,0)
    end=tl.load(PTR+i+1,i<N,0)
    pos=start[:,None]+k[None,:]
    j=tl.load(SRC+pos,pos<end[:,None],0)
    for l in tl.static_range(2):
        c=tl.load(A+2*(b*N+i)+l,i<N,0.)
        a=tl.load(A+2*(b*N+j)+l,pos<end[:,None],0.)
        m=tl.sqrt(tl.maximum(c,tl.max(a,axis=1)))
        if l==0:
            tl.store(T+2*(b*N+i),m,i<N)
        else:
            tl.store(T+2*(b*N+i)+1,tl.where(m>0,1./m,0.),i<N)

@triton.jit
def _pack(X,Q,SRC,DST,Peak,F,V,N,E,C:tl.constexpr,BS:tl.constexpr):
    b=tl.program_id(1)
    i=tl.program_id(0)*BS+tl.arange(0,BS)
    a=tl.load(DST+i,i<E,0).to(tl.int32)+b*N
    j=tl.load(SRC+i,i<E,0).to(tl.int32)+b*N
    z=tl.load(Peak+2*a+1)
    dot=tl.full((BS,),0.,tl.float32)
    for axis in tl.static_range(3):
        dot+=(tl.load(X+9*a+axis)*z)*(tl.load(X+9*j+axis)*z)
    for side in tl.static_range(2):
        idx=a if side==0 else j
        xx=tl.full((BS,),0.,tl.float32)
        xh=tl.full((BS,),0.,tl.float32)
        xs=tl.full((BS,),0.,tl.float32)
        hh=tl.full((BS,),0.,tl.float32)
        hs=tl.full((BS,),0.,tl.float32)
        ss=tl.full((BS,),0.,tl.float32)
        for axis in tl.static_range(3):
            x=tl.load(X+9*idx+axis)*z
            h=tl.load(X+9*idx+3+axis)*z
            s=tl.load(X+9*idx+6+axis)*z
            xx+=x*x
            xh+=x*h
            xs+=x*s
            hh+=h*h
            hs+=h*s
            ss+=s*s
            out=V+(b*E+i)*18+side*9+axis
            tl.store(out,x,i<E)
            tl.store(out+3,h,i<E)
            tl.store(out+6,s,i<E)
            if C==24:
                tl.store(F+(b*E+i)*C+12+side*3+axis,tl.load(Q+idx*3+axis),i<E)
        o=F+(b*E+i)*C+side*6
        tl.store(o,xx,i<E)
        tl.store(o+1,xh,i<E)
        tl.store(o+2,xs,i<E)
        tl.store(o+3,hh,i<E)
        tl.store(o+4,hs,i<E)
        tl.store(o+5,ss,i<E)
    if C==24:
        tl.store(F+(b*E+i)*C+18,dot,i<E)
        tl.store(F+(b*E+i)*C+19,1.,i<E)
        for m in tl.static_range(20,24):tl.store(F+(b*E+i)*C+m,0.,i<E)
    else:
        tl.store(F+(b*E+i)*C+12,dot,i<E)
        tl.store(F+(b*E+i)*C+13,1.,i<E)
        tl.store(F+(b*E+i)*C+14,0.,i<E)
        tl.store(F+(b*E+i)*C+15,0.,i<E)

def pack(g,h,q,graph,pinned,units,physics):
    dst,src,degree,ptr,k=graph
    b,n,_=g.shape
    e=dst.numel()
    mask=pinned.view(-1,n,1)
    x=torch.cat((g*.01,h[...,:3]*.01,h[...,3:]*1e4),-1).masked_fill(mask,0.)
    lengths=x.view(b,n,3,3).square().sum(-1)
    amp=torch.stack((lengths[...,0],lengths.amax(-1)),-1)
    peak=torch.empty_like(amp)
    _peak[(triton.cdiv(n,64),b)](amp,src,ptr,peak,n,e,k,64)
    fields=(q/units).masked_fill(mask,0.) if physics else None
    c=24 if physics else 16
    f=g.new_empty((b,e,c),dtype=torch.bfloat16)
    v=g.new_empty((b,e,6,3))
    _pack[(triton.cdiv(e,128),b)](x,fields,src,dst,peak,f,v,n,e,c,128)
    return f,v,(1.e-4*peak[...,:1]/degree[None,:,None]).masked_fill(mask,0.)
