import torch,triton
import triton.language as tl
from enjade.common.fields import Field
from local_generated import local
@triton.jit
def dot(a,b):
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]
@triton.jit
def add(a,b):
    return a[0]+b[0],a[1]+b[1],a[2]+b[2]
@triton.jit
def mul(a,s):
    return a[0]*s,a[1]*s,a[2]*s
@triton.jit
def cross(a,b):
    return a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]
@triton.jit
def basis(n):
    x=tl.abs(n[0]);y=tl.abs(n[1]);z=tl.abs(n[2])
    a=((x<=y)&(x<=z)).to(tl.float32)
    b=((y<x)&(y<=z)).to(tl.float32)
    t=cross(n,(a,b,1.-a-b))
    t=mul(t,tl.rsqrt(tl.maximum(dot(t,t),1.e-25)))
    return t,cross(n,t)
@triton.jit
def vec(n,t,b,x,y,z):
    return add(mul(n,x),add(mul(t,y),mul(b,z)))
@triton.jit
def load3(ptr,i,s):
    return tl.load(ptr+i),tl.load(ptr+i+s),tl.load(ptr+i+2*s)
@triton.jit
def tangent(z,n):
    return add(z,mul(n,-dot(z,n)))
@triton.jit
def relative(ptr,inp,s,N):
    zero=tl.full(s.shape,0.,tl.float32)
    out=(zero,zero,zero)
    for j in tl.static_range(4):
        i=tl.load(inp+20*s+j).to(tl.int32,bitcast=True)
        valid=(i>=0)&(i<N)
        w=tl.where(valid,tl.load(inp+20*s+4+j),0.)
        out=add(out,mul(load3(ptr,3*tl.where(valid,i,0),1),w))
    return out
@triton.jit
def scatter(G,inp,s,V,ok,N):
    for j in tl.static_range(4):
        i=tl.load(inp+20*s+j).to(tl.int32,bitcast=True)
        w=tl.load(inp+20*s+4+j)
        for k in tl.static_range(3):
            tl.atomic_add(G+3*i+k,w*V[k],mask=ok&(i>=0)&(i<N)&(w!=0))
@triton.jit
def force(n,t,b,g,slip,L,h,c,ct,cb,q,w,mu,eta):
    zero=g*0.
    _,_,_,_,_,_,_,_,_,_,_,_,_,_,fn,fu,fv,_,_,_=local(zero,zero,zero,L,dot(h,t),dot(h,b),g,dot(slip,t),dot(slip,b),c,ct,cb,q,w,mu,eta,dot(n,slip))
    return vec(n,t,b,fn,fu,fv)

@triton.jit
def snapshot(X,Status,Rows,Keys,State,Data,C,T,Inp,Old,OldKeys,U,CAP:tl.constexpr,N):
    count=tl.minimum(tl.load(Status+1),CAP)
    for base in range(tl.program_id(0)*128,count,tl.num_programs(0)*128):
        i=base+tl.arange(0,128)
        slot=tl.load(Rows+i,i<count,-1)
        ok=(slot>=0)&(slot<CAP)
        s=tl.where(ok,slot,0)
        n=load3(State,8*s+4,1)
        y=relative(X,Inp,s,N)
        slip=add(y,mul(load3(Data,s,CAP),-1.))
        gap=dot(n,y)-tl.load(Data+15*CAP+s)
        for j in tl.static_range(2):
            tl.store(OldKeys+s+CAP*j,tl.load(Keys+s+CAP*j),ok)
        for j in tl.static_range(8):
            tl.store(Old+20*s+j,tl.load(Inp+20*s+j),ok)
        values=(n[0],n[1],n[2],slip[0],slip[1],slip[2],gap,tl.load(C+s),tl.load(T+2*s),tl.load(T+2*s+1),tl.load(Data+12*CAP+s),tl.load(Data+13*CAP+s))
        for j in tl.static_range(12):
            tl.store(Old+20*s+8+j,values[j],ok)
        for j in tl.static_range(3):
            tl.store(U+4*s+j,tl.load(State+8*s+j),ok)
        tl.store(U+4*s+3,tl.load(State+8*s+7),ok)

@triton.jit
def correct(I,Status,Rows,Keys,State,Old,OldKeys,U,G,CAP:tl.constexpr,N,INV:tl.constexpr,WIDTH:tl.constexpr):
    count=tl.minimum(tl.load(Status+1),CAP)
    q=tl.load(I+INV).to(tl.float32,bitcast=True)
    width=tl.load(I+WIDTH).to(tl.float32,bitcast=True)
    for base in range(tl.program_id(0)*128,count,tl.num_programs(0)*128):
        i=base+tl.arange(0,128)
        slot=tl.load(Rows+i,i<count,-1)
        ok=(slot>=0)&(slot<CAP)
        s=tl.where(ok,slot,0)
        ok=ok&(tl.load(Keys+s)==tl.load(OldKeys+s))&(tl.load(Keys+s+CAP)==tl.load(OldKeys+s+CAP))
        n=load3(Old,20*s+8,1)
        ns=load3(State,8*s+4,1)
        c=tl.load(Old+20*s+15)
        ok=ok&(dot(n,ns)>.5)&(c>0)
        t,b=basis(n)
        slip=load3(Old,20*s+11,1)
        g,_,ct=load3(Old,20*s+14,1)
        cb,mu,eta=load3(Old,20*s+17,1)
        h=load3(U,4*s,1)
        z=load3(State,8*s,1)
        L=tl.maximum(dot(z,ns),0.)
        T=tangent(add(z,mul(ns,-L)),n)
        old=force(n,t,b,g,slip,tl.maximum(dot(n,h),0.),h,c,ct,cb,q,width,mu,eta)
        new=force(n,t,b,g,slip,L,T,c,ct,cb,q,width,mu,eta)
        diff=mul(add(old,mul(new,-1.)),tl.load(U+4*s+3))
        scatter(G,Old,s,diff,ok,N)

@triton.jit
def planes(X,I,S,Table,Active,State,OA,OH,OC,OT,G,N,PS:tl.constexpr,INV:tl.constexpr,WIDTH:tl.constexpr,TH:tl.constexpr,REF:tl.constexpr,PT:tl.constexpr):
    v=tl.program_id(0)*128+tl.arange(0,128)
    p=tl.program_id(1)
    i=tl.minimum(v,N-1)
    s=p*N+i
    ok=(v<N)&(tl.load(Active+s)!=0)&(tl.load(OA+s)!=0)&(tl.load(OC+s)>0)
    if tl.sum(ok.to(tl.int32),0)>0:
        n=load3(Table,22*p,1)
        t,b=basis(n)
        y=load3(X,3*i,1)
        slip=add(y,mul(load3(S,tl.load(I+REF)+3*i,1),-1.))
        g=dot(n,y)-(tl.load(Table+22*p+3)+tl.load(S+tl.load(I+TH)+i))
        q=tl.load(I+INV).to(tl.float32,bitcast=True)
        width=tl.load(I+WIDTH).to(tl.float32,bitcast=True)
        start=tl.load(I+PT)
        size=tl.load(I+start)
        part=tl.load(I+start+1+i)
        mu=tl.load(I+start+N+(part+1)*size,mask=start>0,other=0).to(tl.float32,bitcast=True)
        mu=tl.where(start>0,mu,tl.load(Table+22*p+8))
        eta=tl.load(Table+22*p+9)
        z=load3(State,s*PS,1)
        h=load3(OH,s*PS,1)
        c=tl.load(OC+s);ct=tl.load(OT+2*s);cb=tl.load(OT+2*s+1)
        old=force(n,t,b,g,slip,tl.maximum(dot(n,h),0.),h,c,ct,cb,q,width,mu,eta)
        new=force(n,t,b,g,slip,tl.maximum(dot(n,z),0.),z,c,ct,cb,q,width,mu,eta)
        for j in tl.static_range(3):
            tl.atomic_add(G+3*i+j,old[j]-new[j],mask=ok)

class Secant:
    def __init__(self,o):
        view=torch.from_dlpack
        w=o.integration;co=o.contact;h=co.history;p=o.plane.data
        self.i=view(w.integers);self.s=view(w.scalars)
        assert int(self.i[0,Field.contact_normal_form])==-2 and not co.area_enabled and co.predictor_flags is None
        self.x=view(w.trial).view(-1,3)
        self.N=len(self.x);self.cap=h.rows.shape[1]
        self.inputs=tuple(map(view,(w.status,h.rows,h.keys,h.state,h.data,co.compliance,co.tangent_compliance,o.assembly.contact_inputs)))
        self.old=(torch.zeros_like(self.inputs[-1]),torch.empty_like(self.inputs[2]),self.x.new_zeros((self.cap,4)))
        self.plane=tuple(map(view,(p.table,p.active,p.state,p.compliance,p.tangent_compliance)))
        self.p=self.plane[1].shape[0]
        self.saved=tuple(torch.empty_like(x) for x in self.plane[1:])
        self.prev=torch.empty_like(self.x);self.delta=torch.zeros_like(self.x)
        assert all(x.is_contiguous() for x in (*self.inputs,*self.plane))
    def save(self):
        self.old[1].fill_(-1)
        snapshot[(32,)](self.x,*self.inputs,*self.old,self.cap,self.N)
        if self.p:
            self.prev.copy_(self.x)
            torch._foreach_copy_(self.saved,self.plane[1:])
    def apply(self):
        self.delta.zero_()
        correct[(32,)](self.i,*self.inputs[:4],*self.old,self.delta,self.cap,self.N,Field.fb_inverse,Field.mesh_width)
        if self.p:
            planes[(triton.cdiv(self.N,128),self.p)](self.prev,self.i,self.s,*self.plane[:3],*self.saved,self.delta,self.N,self.plane[2].shape[2],Field.fb_inverse,Field.plane_width,Field.collision_thickness,Field.old_q,Field.pair_table)
