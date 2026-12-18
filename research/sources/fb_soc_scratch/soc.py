import torch,triton
import triton.language as tl
from enjade.common.fields import Field
from bulk import Bulk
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
# Standard Lorentz cone. Solve L_s v = phi in the two spectral
# directions and the transverse complement to differentiate the square root.
@triton.jit
def merit(g,x,y,L,u,v,c,q,w,mu):
    c=tl.maximum(c,1.e-20)
    k=tl.sqrt(c)
    m=tl.where(mu>0.,mu,1.)
    speed=tl.sqrt(x*x+y*y)
    shift=q*c*L
    a=k*L
    h=tl.where(mu>0.,k*u/m,0.)
    j=tl.where(mu>0.,k*v/m,0.)
    b=(g+tl.minimum(w,shift)+mu*speed)/k
    p=mu*x/k
    r=mu*y/k
    zx=2.*(a*h+b*p)
    zy=2.*(a*j+b*r)
    t=a*a+b*b
    l=h*h+j*j+p*p+r*r
    norm=tl.sqrt(zx*zx+zy*zy)
    ex=zx/tl.maximum(norm,1.e-30)
    ey=zy/tl.maximum(norm,1.e-30)
    sp=tl.sqrt(t+l+norm)
    # Rationalized smaller eigenvalue avoids cancellation near sliding.
    mx=a*p-b*h
    my=a*r-b*j
    sm=tl.sqrt((t-l)*(t-l)+4.*(mx*mx+my*my))/tl.maximum(sp,1.e-30)
    s0=.5*(sp+sm)
    f=s0-a-b
    fx=zx/tl.maximum(sp+sm,1.e-30)-h-p
    fy=zy/tl.maximum(sp+sm,1.e-30)-j-r
    radial=ex*fx+ey*fy
    vp=(f+radial)/tl.maximum(sp,1.e-30)
    vm=tl.where(sm>1.e-6*sp,(f-radial)/tl.maximum(sm,1.e-30),0.)
    v0=.5*(vp+vm)
    vt=.5*(vp-vm)
    vx=ex*vt+(fx-ex*radial)/tl.maximum(s0,1.e-30)
    vy=ey*vt+(fy-ey*radial)/tl.maximum(s0,1.e-30)
    gg=(b*v0+p*vx+r*vy-f)/k
    gl=k*(a*v0+h*vx+j*vy-f)+tl.where(shift<w,q*c*gg,0.)
    gu=tl.where(mu>0.,k*(a*vx+h*v0-fx)/m,c*u)
    gv=tl.where(mu>0.,k*(a*vy+j*v0-fy)/m,c*v)
    gx=mu*((b*vx+p*v0-fx)/k+gg*x/tl.maximum(speed,1.e-30))
    gy=mu*((b*vy+r*v0-fy)/k+gg*y/tl.maximum(speed,1.e-30))
    return gg,gx,gy,gl,gu,gv,.5*f*f,.5*(fx*fx+fy*fy+tl.where(mu>0.,0.,c*(u*u+v*v)))
@triton.jit
def normal_root(y,d,rho,w):
    # d L + min(rho L,w) = y, L>=0
    soft=rho*y<w*(d+rho)
    inv=1./tl.where(soft,d+rho,d)
    return tl.maximum(0.,(y-tl.where(soft,0.,w))*inv),tl.where(y>0.,inv,0.)

@triton.jit
def resolve(g,x,y,h0,h1,h2,c,q,w,mu):
    # Exact local prox on K_mu with capped normal compliance.
    # h=J D^-1 r_bulk. No previous normal or tangential force input.
    c=tl.maximum(c,1.e-20)
    rho=q*c
    s=tl.sqrt(x*x+y*y)
    a=h0-g-mu*s
    b=h1-x
    d=h2-y
    norm=tl.sqrt(b*b+d*d)
    ex=b/tl.maximum(norm,1.e-30)
    ey=d/tl.maximum(norm,1.e-30)
    l0,k0=normal_root(a,c,rho,w)
    slip=norm>mu*c*l0
    l1,k1=normal_root(a+mu*norm,c*(1.+mu*mu),rho,w)
    L=tl.where(slip,l1,l0)
    t=tl.where(slip,mu*L,norm/c)
    return L,t*ex,t*ey,ex,ey,norm,slip,tl.where(slip,k1,k0)

@triton.jit
def point(n,dy,g,h,c,q,w,mu,rz,REV:tl.constexpr):
    t,b=basis(n)
    x=dot(dy,t);y=dot(dy,b)
    L,U,V,ex,ey,norm,slip,k=resolve(g,x,y,dot(n,h),dot(t,h),dot(b,h),c,q,w,mu)
    if not REV:
        return vec(n,t,b,L,U,V)
    else:
        gg,gx,gy,gl,gu,gv,f0,f1=merit(g,x,y,L,U,V,c,q,w,mu)
        gl-=dot(n,rz)
        gu-=dot(t,rz)
        gv-=dot(b,rz)
        radial=ex*gu+ey*gv
        va=k*tl.where(slip,gl+mu*radial,gl)
        fac=mu*L/tl.maximum(norm,1.e-30)
        vb=tl.where(slip,mu*ex*va+fac*(gu-radial*ex),gu/c)
        vd=tl.where(slip,mu*ey*va+fac*(gv-radial*ey),gv/c)
        vs=mu*va/tl.maximum(tl.sqrt(x*x+y*y),1.e-30)
        return vec(n,t,b,gg-va,gx-vb-vs*x,gy-vd-vs*y),vec(n,t,b,va,vb,vd),f0,f1

@triton.jit
def mesh(X,I,Status,Rows,State,Data,C,Inp,H,G,Z,V,M,CAP:tl.constexpr,N,INV:tl.constexpr,WIDTH:tl.constexpr,REV:tl.constexpr):
    count=tl.minimum(tl.load(Status+1),CAP)
    q=tl.load(I+INV).to(tl.float32,bitcast=True)
    w=tl.load(I+WIDTH).to(tl.float32,bitcast=True)
    for base in range(tl.program_id(0)*128,count,tl.num_programs(0)*128):
        i=base+tl.arange(0,128)
        slot=tl.load(Rows+i,i<count,-1)
        ok=(slot>=0)&(slot<CAP)
        s=tl.where(ok,slot,0)
        n=load3(State,8*s+4,1)
        y=relative(X,Inp,s,N)
        h=relative(H,Inp,s,N)
        dy=add(y,mul(load3(Data,s,CAP),-1.))
        g=dot(n,y)-tl.load(Data+15*CAP+s)
        mu=tl.load(Data+12*CAP+s)
        c=tl.load(C+s)
        valid=ok&(c>0.)
        if not REV:
            f=point(n,dy,g,h,c,q,w,mu,h,False)
            scatter(G,Inp,s,f,valid,N)
            for j in tl.static_range(3):
                val=tl.where(valid,f[j],0.)
                tl.store(State+8*s+j,val,ok)
                tl.store(Inp+20*s+17+j,val,ok)
        else:
            gx,v,f0,f1=point(n,dy,g,h,tl.maximum(c,1.e-20),q,w,mu,relative(Z,Inp,s,N),True)
            scatter(G,Inp,s,gx,valid,N)
            scatter(V,Inp,s,v,valid,N)
            tl.atomic_add(M,tl.sum(tl.where(valid,f0,0.)))
            tl.atomic_add(M+1,tl.sum(tl.where(valid,f1,0.)))

@triton.jit
def planes(X,I,S,Table,Active,State,C,Rec,H,G,Z,V,M,N,PS:tl.constexpr,RS:tl.constexpr,INV:tl.constexpr,WIDTH:tl.constexpr,TH:tl.constexpr,REF:tl.constexpr,PT:tl.constexpr,REV:tl.constexpr):
    v=tl.program_id(0)*128+tl.arange(0,128)
    p=tl.program_id(1)
    i=tl.minimum(v,N-1)
    s=p*N+i
    ok=(v<N)&(tl.load(Active+s)!=0)
    if tl.sum(ok.to(tl.int32),0)>0:
        n=load3(Table,22*p,1)
        y=load3(X,3*i,1)
        h=load3(H,3*i,1)
        dy=add(y,mul(load3(S,tl.load(I+REF)+3*i,1),-1.))
        g=dot(n,y)-(tl.load(Table+22*p+3)+tl.load(S+tl.load(I+TH)+i))
        q=tl.load(I+INV).to(tl.float32,bitcast=True)
        w=tl.load(I+WIDTH).to(tl.float32,bitcast=True)
        start=tl.load(I+PT)
        size=tl.load(I+start)
        part=tl.load(I+start+1+i)
        mu=tl.load(I+start+N+(part+1)*size,mask=start>0,other=0).to(tl.float32,bitcast=True)
        mu=tl.where(start>0,mu,tl.load(Table+22*p+8))
        c=tl.load(C+s)
        valid=ok&(c>0.)
        if not REV:
            f=point(n,dy,g,h,c,q,w,mu,h,False)
            for j in tl.static_range(3):
                val=tl.where(valid,f[j],0.)
                tl.store(State+PS*s+j,val,ok)
                tl.store(Rec+RS*s+j,val,ok)
                tl.atomic_add(G+3*i+j,val,mask=valid)
        else:
            gx,adj,f0,f1=point(n,dy,g,h,tl.maximum(c,1.e-20),q,w,mu,load3(Z,3*i,1),True)
            for j in tl.static_range(3):
                tl.atomic_add(G+3*i+j,gx[j],mask=valid)
                tl.atomic_add(V+3*i+j,adj[j],mask=valid)
            tl.atomic_add(M,tl.sum(tl.where(valid,f0,0.)))
            tl.atomic_add(M+1,tl.sum(tl.where(valid,f1,0.)))

from bulk import Free
class Contact:
    def __init__(self,o,n):
        view=torch.from_dlpack
        w=o.integration;co=o.contact;h=co.history;p=o.plane.data
        self.i=view(w.integers);self.s=view(w.scalars)
        assert not co.area_enabled and co.predictor_flags is None and not int(self.i[0,Field.body_soft_contact_width])
        self.x=view(w.trial).view(-1,3)
        self.N=len(self.x);self.n=n;self.cap=h.rows.shape[1]
        self.metric=self.x.new_zeros(2)
        self.inputs=tuple(map(view,(w.status,h.rows,h.state,h.data,co.compliance,o.assembly.contact_inputs)))
        self.plane=tuple(map(view,(p.table,p.active,p.state,p.compliance,p.recovered)))
        self.p=self.plane[1].shape[0]
        self.free=Free(o)
        self.diag=view(o.assembly.data.bulk_diagonal).view(-1)[:3*self.N].view(self.N,3)
        self.h=torch.zeros_like(self.x)
        self.v=torch.zeros_like(self.x)
        self.g=torch.zeros_like(self.x)
        self.z=torch.zeros_like(self.x)
        assert all(t.is_contiguous() for t in (*self.inputs,*self.plane))
        assert not self.p or self.plane[4].shape[2]>=3
        o.contact_recovery.calls=()
    def evaluate(self,out,rev):
        if not rev:
            self.free()
            self.h[:self.n].copy_(self.free.r[:self.n]/self.diag[:self.n].clamp_min(1.e-10))
            out.copy_(-self.free.r)
        else:
            self.v.zero_();self.metric.zero_();out.zero_()
        mesh[(32,)](self.x,self.i,*self.inputs,self.h,out,self.z,self.v,self.metric,self.cap,self.N,Field.fb_inverse,Field.mesh_width,rev)
        if self.p:
            planes[(triton.cdiv(self.N,128),self.p)](self.x,self.i,self.s,*self.plane,self.h,out,self.z,self.v,self.metric,self.N,self.plane[2].shape[2],self.plane[4].shape[2],Field.fb_inverse,Field.plane_width,Field.collision_thickness,Field.old_q,Field.pair_table,rev)

class Operator:
    def __init__(self,be,owners,n,train):
        self.contacts={o:Contact(o,n) for o in owners}
        self.bulk=Bulk(be,owners) if train else None
        self.be=be
    def refresh(self,owners):
        for o in owners:self.contacts[o].evaluate(self.be.outputs[o],False)
    def score(self,world,post):
        sel=world.sel;idx=world.idx
        def gather(a):
            return torch.stack(list(a)).index_select(0,sel).index_select(1,idx)
        r=-post
        inv=1./gather(op.diag for op in self.contacts.values()).clamp_min(1.e-10)
        z=r*inv
        full=torch.zeros((len(self.contacts),len(next(iter(self.contacts.values())).x),3),device=z.device)
        full[sel[:,None],idx[None,:]]=z
        for j,op in enumerate(self.contacts.values()):
            op.z.copy_(full[j])
            op.evaluate(op.g,True)
        full[sel[:,None],idx[None,:]]=z+inv*gather(op.v for op in self.contacts.values())
        torch._foreach_copy_(list(self.bulk.z.values()),list(full.unbind()))
        world.stage(lambda o:self.bulk.apply(o,self.bulk.y[o],self.bulk.z[o]))
        vjp=gather(self.bulk.y.values())+gather(op.g for op in self.contacts.values())
        a,b=torch.stack([op.metric for op in self.contacts.values()]).index_select(0,sel).unbind(1)
        dyn=.5*(r*z).sum((1,2))
        return dyn+a+b,vjp,dyn,a,b,r
