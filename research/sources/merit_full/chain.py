from geometry import shell,diag3,prod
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
def geometry(X,D,I,S,Inp,Bulk,H,G,Anchor,Trial,Before,s,ok,N,n,t,b,y,d,slip,ot,episode,a1,a2,a3,gu,gv,gg,gx,gy,gc,cu,cv,gs,REF:tl.constexpr):
    zero=0.*a1
    u=(zero,zero,zero)
    v=(zero,zero,zero)
    diag=(zero,zero,zero)
    coeff=()
    W=()
    ids=()
    inv=()
    A=()
    B=()
    count=zero
    # Two independent free barycentric coordinates across both simplices.
    for j in tl.static_range(4):
        idx=tl.load(Inp+20*s+j).to(tl.int32,bitcast=True)
        i=tl.maximum(idx,0)
        w=tl.where(idx>=0,tl.load(Inp+20*s+4+j),0.)
        h=diag3(Bulk,i)
        diag=add(diag,mul(h,w*w))
        pivot=tl.full(s.shape,j,tl.int32)
        for k in tl.static_range(j):
            pivot=tl.where(W[k]*w>0,k,pivot)
        free=pivot!=j
        A+=(tl.where(free&(count==0),1.,0.),)
        B+=(tl.where(free&(count==1),1.,0.),)
        coeff+=(pivot,)
        count+=free.to(tl.float32)
        W+=(w,)
        ids+=(i,)
        inv+=(h,)
    da=vec(n,t,b,a1,a2,a3)
    dy=mul(n,gg)
    ds=vec(n,t,b,gs,gx,gy)
    dn=add(add(mul(d,a1),mul(y,gg)),add(mul(slip,gs),mul(prod(diag,n),2.*gc)))
    dt=add(add(mul(d,a2),mul(slip,gx)),add(mul(ot,gu),mul(prod(diag,t),2.*cu)))
    db=add(add(mul(d,a3),mul(slip,gy)),add(mul(ot,gv),mul(prod(diag,b),2.*cv)))
    dn=add(dn,cross(t,db))
    dt=add(dt,cross(db,n))
    xx=tl.abs(n[0]);yy=tl.abs(n[1]);zz=tl.abs(n[2])
    ax=((xx<=yy)&(xx<=zz)).to(tl.float32)
    ay=((yy<xx)&(yy<=zz)).to(tl.float32)
    axis=(ax,ay,1.-ax-ay)
    r=cross(n,axis)
    dn=add(dn,mul(cross(axis,tangent(dt,t)),tl.rsqrt(tl.maximum(1.e-24,dot(r,r)))))
    rel=relative(Anchor,Inp,s,N)
    gn=mul(tangent(dn,n),1./tl.maximum(dot(n,rel),1.e-12))
    gd=vec(prod(n,n),prod(t,t),prod(b,b),gc,cu,cv)
    AA=()
    BB=()
    gu0=zero
    gv0=zero
    for j in tl.static_range(4):
        aa=A[j]
        bb=B[j]
        for k in tl.static_range(4):
            aa-=tl.where(coeff[k]==j,A[k],0.)
            bb-=tl.where(coeff[k]==j,B[k],0.)
        AA+=(aa,)
        BB+=(bb,)
        i=ids[j]
        x=load3(X,3*i,1)
        step=load3(D,3*i,1)
        past=load3(S,tl.load(I+REF)+3*i,1)
        point=load3(Anchor,3*i,1)
        u=add(u,mul(point,aa))
        v=add(v,mul(point,bb))
        gw=dot(da,step)+dot(dy,x)+dot(ds,add(x,mul(past,-1.)))+2.*W[j]*dot(gd,inv[j])
        gu0+=aa*gw
        gv0+=bb*gw
        gh=mul(prod(gd,prod(inv[j],inv[j])),-episode*W[j]*W[j])
        for k in tl.static_range(3):
            tl.atomic_add(H+3*i+k,gh[k],mask=ok&(W[j]!=0))
    uu=dot(u,u)+tl.where(count<1,1.,0.)
    vv=dot(v,v)+tl.where(count<2,1.,0.)
    uv=dot(u,v)
    det=uu*vv-uv*uv
    gu0+=dot(gn,u)
    gv0+=dot(gn,v)
    denom=tl.where(det>1.e-8*uu*vv,det,1.)
    pu=(vv*gu0-uv*gv0)/denom
    pv=(uu*gv0-uv*gu0)/denom
    base=add(gn,add(mul(u,-pu),mul(v,-pv)))
    for j in tl.static_range(4):
        adj=mul(add(mul(base,W[j]),mul(rel,-AA[j]*pu-BB[j]*pv)),episode)
        for k in tl.static_range(3):
            # Condition only on the native DAT admission ratios. Every contact contributes.
            addr=3*ids[j]+k
            old=tl.load(Before+addr)
            target=tl.load(Trial+addr)
            accepted=tl.load(Anchor+addr)
            scale=tl.where(target==old,1.,tl.minimum(1.,tl.maximum(0.,(accepted-old)/(target-old))))
            tl.atomic_add(G+addr,adj[k]*scale,mask=ok&(W[j]!=0))

@triton.jit
def mesh(X,D,I,Status,Rows,Keys,State,Data,C,T,Inp,Old,OldKeys,OldN,G,Metric,S,Bulk,H,Anchor,Trial,Before,REF:tl.constexpr,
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
        a1,a2,a3,gl,gu,gv,gg,gx,gy,gc,cu,cv,gs,value,fn,fu,fv,kn,ku,kv=local(dot(n,d),dot(t,d),dot(b,d),L,dot(h,t),dot(h,b),gap,dot(t,slip),dot(b,slip),c,tl.load(T+2*s),tl.load(T+2*s+1),q,w,mu,eta,dot(n,slip))
        native=load3(Inp,20*s+8,1)
        tl.atomic_add(Metric+4,tl.sum(ok.to(tl.float32)))
        direct=add(native,mul(vec(n,t,b,a1,a2,a3),episode))
        scatter(G,Inp,s,direct,ok,N)
        os=tl.where(same,s,0)
        no=load3(OldN,os*3,1)
        z=add(load3(Old,20*os+8,1),mul(mat(Old,os,relative(D,Old,os,N)),-1.))
        old_t=tangent(z,no)
        old_t=mul(old_t,tl.minimum(1.,mu*L*tl.rsqrt(tl.maximum(dot(old_t,old_t),1.e-30))))
        ot=add(mul(old_t,same.to(tl.float32)),mul(tangent(h,n),(~same).to(tl.float32)))
        geometry(X,D,I,S,Inp,Bulk,H,G,Anchor,Trial,Before,s,ok,N,n,t,b,y,d,slip,ot,episode,a1,a2,a3,gu,gv,gg,gx,gy,gc,cu,cv,gs,REF)
        adj=recovery(z,no,n,mu,gl,add(mul(t,gu),mul(b,gv)))
        via=mul(mat(Old,os,adj),-episode)
        scatter(G,Old,os,via,ok&same&(L>0.),N)
        tl.atomic_add(Metric,tl.sum(tl.where(ok,value*episode,0.)))
        diff=add(native,mul(vec(n,t,b,fn,fu,fv),-episode))
        tl.atomic_add(Metric+1,tl.sum(tl.where(ok,dot(diff,diff),0.)))
        tl.atomic_add(Metric+2,tl.sum(tl.where(ok,dot(native,native),0.)))
        tl.atomic_add(Metric+3,tl.sum(tl.where(ok&same&(L>0.),dot(via,via),0.)))

@triton.jit
def planes(X,D,I,S,Table,Active,State,C,T,OA,OH,OC,OT,G,Metric,Bulk,H,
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
        a1,a2,a3,gl,gu,gv,gg,gx,gy,gc,cu,cv,gs,value,fn,fu,fv,kn,ku,kv=local(dn,du,dv,L,dot(t,h),dot(b,h),g,x,z,tl.load(C+s),tl.load(T+2*s),tl.load(T+2*s+1),q,w,mu,eta,ns)
        ih=diag3(Bulk,i)
        gd=vec(prod(n,n),prod(t,t),prod(b,b),gc,cu,cv)
        gh=mul(prod(gd,prod(ih,ih)),-1.)
        for k in tl.static_range(3):
            tl.atomic_add(H+3*i+k,gh[k],mask=ok)
        direct=vec(n,t,b,a1+fn,a2+fu,a3+fv)
        h0=load3(OH,s*PS,1)
        zero=tl.full((128,),0.,tl.float32)
        j0,j1,j2,j3,j4,j5,j6,j7,j8,j9,j10,j11,j12,j13,an,au,av,cn,cu,cv=local(zero,zero,zero,tl.maximum(dot(n,h0),0.),dot(t,h0),dot(b,h0),g,x,z,tl.load(OC+s),tl.load(OT+2*s),tl.load(OT+2*s+1),q,w,mu,eta,ns)
        prior=vec(n,t,b,an-cn*dn,au-cu*du,av-cv*dv)
        adj=recovery(prior,n,n,mu,gl,add(mul(t,gu),mul(b,gv)))
        via=vec(n,t,b,-cn*dot(n,adj),-cu*dot(t,adj),-cv*dot(b,adj))
        live=(tl.load(OA+s)!=0)&(L>0.)
        for j in tl.static_range(3):
            tl.atomic_add(G+3*i+j,direct[j]+tl.where(live,via[j],0.),mask=ok)
        tl.atomic_add(Metric,tl.sum(tl.where(ok,value,0.)))
        tl.atomic_add(Metric+3,tl.sum(tl.where(ok&live,dot(via,via),0.)))

class Contact:
    def __init__(self,o):
        view=torch.from_dlpack
        w=o.integration;co=o.contact;h=co.history;p=o.plane.data
        self.i=view(w.integers);self.s=view(w.scalars)
        assert int(self.i[0,Field.contact_normal_form])==-2 and int(self.i[0,Field.freeze_friction_recovery])==0
        assert not co.area_enabled and co.predictor_flags is None
        self.x=view(w.trial).view(-1,3);self.prev=torch.empty_like(self.x)
        self.bulk=view(o.assembly.data.bulk_diagonal)
        self.H=torch.zeros_like(self.x)
        self.elements=view(o.assembly.local.plan.elements).view(torch.int32)
        self.prior=view(o.assembly.local.prior1)
        self.tri=o.assembly.local.plan.tri_count
        self.N=len(self.x);self.cap=h.rows.shape[1]
        self.anchor=view(w.anchor)
        self.before=torch.empty_like(self.anchor)
        self.metric=self.x.new_zeros(5)
        self.inputs=tuple(map(view,(w.status,h.rows,h.keys,h.state,h.data,co.compliance,co.tangent_compliance,o.assembly.contact_inputs)))
        self.old=(torch.zeros_like(self.inputs[-1]),torch.empty_like(self.inputs[2]),self.x.new_zeros((self.cap,3)))
        self.plane=tuple(map(view,(p.table,p.active,p.state,p.compliance,p.tangent_compliance)))
        self.p=self.plane[1].shape[0]
        self.saved=tuple(torch.empty_like(x) for x in self.plane[1:])
        assert all(x.is_contiguous() for x in (*self.inputs,*self.plane))
        assert self.plane[2].shape[2] in (4,8) or not self.p,[x.shape for x in self.plane]
    def snapshot(self):
        self.prev.copy_(self.x)
        self.before.copy_(self.anchor)
        self.old[1].fill_(-1)
        save_mesh[(32,)](*self.inputs[:4],self.inputs[-1],*self.old,self.cap)
        if self.p:torch._foreach_copy_(self.saved,self.plane[1:])
    def score(self,d,out):
        self.metric.zero_()
        self.H.zero_()
        mesh[(32,)](self.prev,d,self.i,*self.inputs,*self.old,out,self.metric,self.s,self.bulk,self.H,self.anchor,self.x,self.before,Field.old_q,self.cap,self.N,Field.fb_inverse,Field.mesh_width)
        if self.p:
            planes[(triton.cdiv(self.N,128),self.p)](self.prev,d,self.i,self.s,*self.plane,*self.saved,out,self.metric,self.bulk,self.H,self.N,self.plane[2].shape[2],Field.fb_inverse,Field.plane_width,Field.collision_thickness,Field.old_q,Field.pair_table)

        for start,count,bend in [(0,self.tri,False),(self.tri,len(self.elements)-self.tri,True)]:
            if count:shell[(triton.cdiv(count,128),)](self.x,self.elements,self.prior,self.H,out,start,count,bend)
