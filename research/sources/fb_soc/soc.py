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
def disk_vjp(t,R,v):
    length=tl.sqrt(tl.maximum(dot(t,t),1.e-30))
    unit=mul(t,1./length)
    radial=dot(v,unit)
    v2=add(v,mul(unit,-radial))
    return add(mul(v,tl.where(length<=R,1.,0.)),mul(v2,tl.where(length>R,R/length,0.))),tl.where(length>R,radial,0.)
@triton.jit
def recovery(z,no,n,mu,gl,gt):
    # z=F_old-K_old J_old d. Project, then transport old traction into new frame.
    load=dot(z,no)
    cap=mu*tl.maximum(load,0.)
    t=tangent(z,no)
    length=tl.sqrt(tl.maximum(dot(t,t),1.e-30))
    tnew=tangent(mul(t,tl.minimum(1.,cap/length)),n)
    v,dr=disk_vjp(tnew,cap,gt)
    u,ds=disk_vjp(t,cap,tangent(v,n))
    result=add(mul(no,gl+mu*(dr+ds)),tangent(u,no))
    return mul(result,((load>0)&(dot(no,n)>.5)).to(tl.float32))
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
def mat(P,s,v):
    a,b,c=load3(P,20*s+11,1)
    d,e,f=load3(P,20*s+14,1)
    return dot((a,b,c),v),dot((b,d,e),v),dot((c,e,f),v)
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
def save_mesh(Status,Rows,Keys,State,Inp,Old,OldKeys,OldN,CAP:tl.constexpr):
    count=tl.minimum(tl.load(Status+1),CAP)
    for base in range(tl.program_id(0)*128,count,tl.num_programs(0)*128):
        i=base+tl.arange(0,128)
        s=tl.load(Rows+i,i<count,-1)
        ok=(s>=0)&(s<CAP)
        for j in tl.static_range(2):tl.store(OldKeys+s+CAP*j,tl.load(Keys+s+CAP*j,ok,0),ok)
        for j in tl.static_range(3):tl.store(OldN+3*s+j,tl.load(State+8*s+j+4,ok,0.),ok)
        for j in tl.static_range(17):tl.store(Old+20*s+j,tl.load(Inp+20*s+j,ok,0.),ok)
@triton.jit
def mesh(X,D,I,Status,Rows,Keys,State,Data,C,T,Inp,Old,OldKeys,OldN,G,Metric,Z,REV:tl.constexpr,
         CAP:tl.constexpr,N,INV:tl.constexpr,WIDTH:tl.constexpr):
    count=tl.minimum(tl.load(Status+1),CAP)
    q=tl.load(I+INV).to(tl.float32,bitcast=True)
    w=tl.load(I+WIDTH).to(tl.float32,bitcast=True)
    for base in range(tl.program_id(0)*128,count,tl.num_programs(0)*128):
        i=base+tl.arange(0,128)
        slot=tl.load(Rows+i,i<count,-1)
        ok=(slot>=0)&(slot<CAP)
        s=tl.where(ok,slot,0)
        same=(tl.load(Keys+s)==tl.load(OldKeys+s))&(tl.load(Keys+s+CAP)==tl.load(OldKeys+s+CAP))
        n=load3(State,8*s+4,1)
        t,b=basis(n)
        y=relative(X,Inp,s,N)
        d=relative(D,Inp,s,N)
        slip=add(y,mul(load3(Data,s,CAP),-1.))
        gap=dot(n,y)-tl.load(Data+15*CAP+s)
        mu=tl.load(Data+12*CAP+s)
        eta=tl.load(Data+13*CAP+s)
        c=tl.load(C+s)
        ok=ok&(c>0.)
        h=load3(State,8*s,1)
        L=tl.maximum(dot(h,n),0.)
        episode=tl.load(State+8*s+7)

        native=load3(Inp,20*s+8,1)
        if not REV:
            scatter(G,Inp,s,add(native,mul(h,-episode)),ok,N)
        else:
            gg,gx,gy,gl,gu,gv,f0,f1=merit(gap,dot(t,slip),dot(b,slip),L,dot(t,h),dot(b,h),c,q,w,mu)
            scatter(G,Inp,s,mul(vec(n,t,b,gg,gx,gy),episode),ok,N)
            rz=relative(Z,Inp,s,N)
            gl-=dot(n,rz)
            gu-=dot(t,rz)
            gv-=dot(b,rz)
            os=tl.where(same,s,0)
            no=load3(OldN,os*3,1)
            z=add(load3(Old,20*os+8,1),mul(mat(Old,os,relative(D,Old,os,N)),-1.))
            adj=recovery(z,no,n,mu,gl,add(mul(t,gu),mul(b,gv)))
            via=mul(mat(Old,os,adj),-episode)
            scatter(G,Old,os,via,ok&same&(L>0.),N)
            tl.atomic_add(Metric,tl.sum(tl.where(ok,f0*episode,0.)))
            tl.atomic_add(Metric+1,tl.sum(tl.where(ok,f1*episode,0.)))

@triton.jit
def planes(X,D,I,S,Table,Active,State,C,T,OA,OH,OC,OT,G,Metric,Z,REV:tl.constexpr,
           N,PS:tl.constexpr,INV:tl.constexpr,WIDTH:tl.constexpr,
           TH:tl.constexpr,REF:tl.constexpr,PT:tl.constexpr):
    v=tl.program_id(0)*128+tl.arange(0,128)
    p=tl.program_id(1)
    i=tl.minimum(v,N-1)
    s=p*N+i
    ok=(v<N)&(tl.load(Active+s)!=0)&(tl.load(C+s)>0)
    if tl.sum(ok.to(tl.int32),0)>0:
        n=load3(Table,22*p,1)
        t,b=basis(n)
        y=load3(X,3*i,1)
        d=load3(D,3*i,1)
        slip=add(y,mul(load3(S,tl.load(I+REF)+3*i,1),-1.))
        g=dot(n,y)-(tl.load(Table+22*p+3)+tl.load(S+tl.load(I+TH)+i))
        x=dot(t,slip);z=dot(b,slip);ns=dot(n,slip)
        h=load3(State,s*PS,1)
        q=tl.load(I+INV).to(tl.float32,bitcast=True)
        w=tl.load(I+WIDTH).to(tl.float32,bitcast=True)
        start=tl.load(I+PT)
        size=tl.load(I+start)
        part=tl.load(I+start+1+i)
        mu=tl.load(I+start+N+(part+1)*size,mask=start>0,other=0).to(tl.float32,bitcast=True)
        mu=tl.where(start>0,mu,tl.load(Table+22*p+8))
        eta=tl.load(Table+22*p+9)
        L=tl.maximum(dot(n,h),0.)
        dn=dot(n,d);du=dot(t,d);dv=dot(b,d)

        zero=tl.full((128,),0.,tl.float32)
        if not REV:
            _,_,_,_,_,_,_,_,_,_,_,_,_,_,fn,fu,fv,_,_,_=local(zero,zero,zero,L,dot(t,h),dot(b,h),g,x,z,tl.load(C+s),tl.load(T+2*s),tl.load(T+2*s+1),q,w,mu,eta,ns)
            corr=add(vec(n,t,b,fn,fu,fv),mul(h,-1.))
            for j in tl.static_range(3):
                tl.atomic_add(G+3*i+j,corr[j],mask=ok)
        else:
            gg,gx,gy,gl,gu,gv,f0,f1=merit(g,x,z,L,dot(t,h),dot(b,h),tl.load(C+s),q,w,mu)
            direct=vec(n,t,b,gg,gx,gy)
            rz=load3(Z,3*i,1)
            gl-=dot(n,rz)
            gu-=dot(t,rz)
            gv-=dot(b,rz)
            h0=load3(OH,s*PS,1)
            _,_,_,_,_,_,_,_,_,_,_,_,_,_,an,au,av,cn,cu,cv=local(zero,zero,zero,tl.maximum(dot(n,h0),0.),dot(t,h0),dot(b,h0),g-dn,x-du,z-dv,tl.load(OC+s),tl.load(OT+2*s),tl.load(OT+2*s+1),q,w,mu,eta,ns-dn)
            prior=vec(n,t,b,an-cn*dn,au-cu*du,av-cv*dv)
            adj=recovery(prior,n,n,mu,gl,add(mul(t,gu),mul(b,gv)))
            via=vec(n,t,b,-cn*dot(n,adj),-cu*dot(t,adj),-cv*dot(b,adj))
            live=(tl.load(OA+s)!=0)&(L>0.)
            for j in tl.static_range(3):
                tl.atomic_add(G+3*i+j,direct[j]+tl.where(live,via[j],0.),mask=ok)
            tl.atomic_add(Metric,tl.sum(tl.where(ok,f0,0.)))
            tl.atomic_add(Metric+1,tl.sum(tl.where(ok,f1,0.)))

class Contact:
    def __init__(self,o):
        view=torch.from_dlpack
        w=o.integration;co=o.contact;h=co.history;p=o.plane.data
        self.i=view(w.integers);self.s=view(w.scalars)
        assert int(self.i[0,Field.contact_normal_form])==-2 and int(self.i[0,Field.freeze_friction_recovery])==0
        assert not int(self.i[0,Field.body_soft_contact_width]) and not co.area_enabled and co.predictor_flags is None
        self.x=view(w.trial).view(-1,3);self.prev=torch.empty_like(self.x)
        self.N=len(self.x);self.cap=h.rows.shape[1]
        self.metric=self.x.new_zeros(4)
        self.inputs=tuple(map(view,(w.status,h.rows,h.keys,h.state,h.data,co.compliance,co.tangent_compliance,o.assembly.contact_inputs)))
        self.old=(torch.zeros_like(self.inputs[-1]),torch.empty_like(self.inputs[2]),self.x.new_zeros((self.cap,3)))
        self.plane=tuple(map(view,(p.table,p.active,p.state,p.compliance,p.tangent_compliance)))
        self.p=self.plane[1].shape[0]
        self.saved=tuple(torch.empty_like(x) for x in self.plane[1:])
        assert all(x.is_contiguous() for x in (*self.inputs,*self.plane))
        assert self.plane[2].shape[2] in (4,8) or not self.p,[x.shape for x in self.plane]
    def snapshot(self):
        self.prev.copy_(self.x)
        self.old[1].fill_(-1)
        save_mesh[(32,)](*self.inputs[:4],self.inputs[-1],*self.old,self.cap)
        if self.p:torch._foreach_copy_(self.saved,self.plane[1:])
    def score(self,d,out,z,rev):
        self.metric.zero_()
        mesh[(32,)](self.x,d,self.i,*self.inputs,*self.old,out,self.metric,z,rev,self.cap,self.N,Field.fb_inverse,Field.mesh_width)
        if self.p:
            planes[(triton.cdiv(self.N,128),self.p)](self.x,d,self.i,self.s,*self.plane,*self.saved,out,self.metric,z,rev,self.N,self.plane[2].shape[2],Field.fb_inverse,Field.plane_width,Field.collision_thickness,Field.old_q,Field.pair_table)

from bulk import Bulk
class Operator:
    def __init__(self,be,owners):
        self.contacts={o:Contact(o) for o in owners}
        self.bulk=Bulk(be,owners)
        self.be=be
        self.out=self.bulk.y
        self.z=self.bulk.z
        self.w=be.energy_diagonals
    def snapshot(self,world):
        for o in world.owners:self.contacts[o].snapshot()
    def score(self,world,post):
        sel=world.sel;idx=world.idx
        def stage(o,rev):
            op=self.contacts[o]
            out=self.out[o]
            if not rev:out.zero_()
            # Bulk tangent has already finished on the native streams.
            op.score(op.x-op.prev,out,self.z[o],rev)
        for o in world.owners:stage(o,False)
        def gather(a):
            return torch.stack(list(a)).index_select(0,sel).index_select(1,idx)
        r=gather(self.out.values())-post
        z=r/gather(self.w).clamp_min(1.e-10)
        full=torch.zeros((len(self.z),len(next(iter(self.z.values()))),3),device=z.device)
        full[sel[:,None],idx[None,:]]=z
        torch._foreach_copy_(list(self.z.values()),list(full.unbind()))
        world.stage(lambda o:self.bulk.apply(o,self.out[o],self.z[o]))
        for o in world.owners:stage(o,True)
        vjp=gather(self.out.values())
        normal,tangent=torch.stack([op.metric for op in self.contacts.values()]).index_select(0,sel)[:,:2].unbind(1)
        balance=.5*(r*z).sum((1,2))
        return balance+normal+tangent,vjp,balance,normal,tangent,r
