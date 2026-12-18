"""Directional contraction of enjade shell factors. Free cloth against meshes, no planes."""
import torch
import triton
import triton.language as T
from enjade.common.fields import Field

@triton.jit
def dot(a,b):
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]

@triton.jit
def sub(a,b):
    return (a[0]-b[0],a[1]-b[1],a[2]-b[2])

@triton.jit
def add(a,b,u,v):
    return (u*a[0]+v*b[0],u*a[1]+v*b[1],u*a[2]+v*b[2])

@triton.jit
def load3(P,i,N:T.constexpr):
    m=(i>=0)&(i<N)
    return (T.load(P+3*i,m,0.),T.load(P+3*i+1,m,0.),T.load(P+3*i+2,m,0.))

@triton.jit
def col(P,i,S:T.constexpr):
    return (T.load(P+i),T.load(P+i+S),T.load(P+i+2*S))

@triton.jit
def _element(P,F,Table,Out,N:T.constexpr,S:T.constexpr,First:T.constexpr,End:T.constexpr,Hinge:T.constexpr,B:T.constexpr):
    idx=First+T.program_id(0)*B+T.arange(0,B)
    i=T.minimum(idx,End-1)
    t=Table+17*i
    p=load3(P,T.load(t),N)
    q=load3(P,T.load(t+1),N)
    r=load3(P,T.load(t+2),N)
    if Hinge:
        s=load3(P,T.load(t+3),N)
        z=dot(p,col(F,i,S))+dot(q,col(F,i+3*S,S))+dot(r,col(F,i+6*S,S))+dot(s,col(F,i+9*S,S))
        bend=T.load(F+i+12*S)*z*z
        v=add(add(p,q,T.load(F+i),T.load(F+i+S)),add(r,s,T.load(F+i+2*S),T.load(F+i+3*S)),1.,1.)
        val=T.where(T.load(F+i+31*S)==3.,T.load(F+i+4*S)*dot(v,v),bend)
    else:
        a=add(sub(q,p),sub(r,p),T.load(F+i+6*S),T.load(F+i+8*S))
        b=add(sub(q,p),sub(r,p),T.load(F+i+7*S),T.load(F+i+15*S))
        f=col(F,i,S)
        g=col(F,i+3*S,S)
        normal=col(F,i+24*S,S)
        da=dot(a,normal)
        db=dot(b,normal)
        m=dot(a,col(F,i+9*S,S))+dot(b,col(F,i+12*S,S))
        prod=dot(normal,(a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]))
        af=dot(a,f)
        bg=dot(b,g)
        shear=dot(a,g)+dot(b,f)
        val=T.load(F+i+16*S)*m*m+T.load(F+i+30*S)*(dot(a,a)+dot(b,b))
        val-=T.load(F+i+27*S)*da*da+2*T.load(F+i+28*S)*da*db+T.load(F+i+29*S)*db*db
        val+=2*T.load(F+i+31*S)*prod+T.load(F+i+18*S)*(2*af*af+2*bg*bg+shear*shear)
        val=T.where(T.load(F+i+19*S)!=0.,val*T.load(F+i+17*S),0.)
    T.store(Out+T.program_id(0),T.sum(T.where(idx<End,val,0.),0))

@triton.jit
def _contact(P,C,Rows,Status,Out,N:T.constexpr,Cap:T.constexpr,Stride:T.constexpr,B:T.constexpr):
    block=T.program_id(0)
    if block*B<T.load(Status+1):
        i=block*B+T.arange(0,B)
        slot=T.load(Rows+i,(i<T.load(Status+1))&(i<Cap),-1)
        live=(slot>=0)&(slot<Cap)
        ptr=C+T.where(live,slot,0)*Stride
        x=T.full((B,),0.,T.float32)
        y=T.full((B,),0.,T.float32)
        z=T.full((B,),0.,T.float32)
        for k in T.static_range(4):
            v=T.load(ptr+k).to(T.int32,bitcast=True)
            w=T.load(ptr+4+k)
            a=load3(P,v,N)
            x+=w*a[0]
            y+=w*a[1]
            z+=w*a[2]
        value=x*(x*T.load(ptr+11)+2*y*T.load(ptr+12)+2*z*T.load(ptr+13))+y*(y*T.load(ptr+14)+2*z*T.load(ptr+15))+z*z*T.load(ptr+16)
        T.store(Out+block,T.sum(T.where(live,value,0.),0))
    else:
        T.store(Out+block,0.)

@triton.jit
def _mass(P,M,DT,Out,N:T.constexpr,B:T.constexpr):
    i=T.program_id(0)*B+T.arange(0,B)
    v=load3(P,i,N)
    dt=T.load(DT)
    T.store(Out+T.program_id(0),T.sum(T.load(M+i,i<N,0.)*dot(v,v),0)/(dt*dt))

class Quadratic:
    def __init__(self,o,free):
        view=torch.from_dlpack
        assert not o.plane.planes and not o.assembly.tetrahedral and not o.contact.area_enabled
        self.n=free.n
        self.free=free
        self.rows=view(o.contact.history.rows)[0]
        self.C=view(o.assembly.contact_inputs)[0]
        self.status=view(o.integration.status)[0]
        assert self.C.stride(1)==1 and self.rows.is_contiguous() and self.C.shape[0]==len(self.rows)
        assert free.table.shape[1]==17 and free.factors.stride(1)==1
        self.block=128
        parts=[triton.cdiv(count,self.block) for count in (self.n,free.triangles,len(free.table)-free.triangles,len(self.rows))]
        self.buf=torch.empty(sum(parts),device='cuda')
        self.parts=self.buf.split(parts)
        self.form=int(view(o.integration.integers)[0,Field.contact_normal_form])
        assert self.form==-1
    def __call__(self,p):
        f=self.free
        assert p.is_contiguous() and p.numel()==3*self.n
        _mass[(len(self.parts[0]),)](p,f.mass,f.dt,self.parts[0],self.n,self.block)
        for index,(lo,hi) in enumerate(((0,f.triangles),(f.triangles,len(f.table)))):
            dest=self.parts[index+1]
            if hi>lo:
                _element[(len(dest),)](p,f.factors,f.table,dest,self.n,f.factors.stride(0),lo,hi,bool(index),self.block)
        _contact[(len(self.parts[3]),)](p,self.C,self.rows,self.status,self.parts[3],self.n,len(self.rows),self.C.stride(0),self.block)
        return self.buf.sum(dtype=torch.float64)
