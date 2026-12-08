"""Post-trial cloth merit. Native FB owns advancement and all solver history.

Both endpoints use the refreshed contact stencil, frozen incoming multipliers
and post-assembly compliance. Only the new trial is differentiated. Native
element forces are exact negative elastic gradients for the undamped shells
used by the recorded corpus. Contact gradients come from the proximal AL.
"""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from enjade.common.fields import Field


@triton.jit
def _dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]


@triton.jit
def _cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


@triton.jit
def _sub(a, b):
    return (a[0]-b[0], a[1]-b[1], a[2]-b[2])


@triton.jit
def _mul(a, s):
    return (a[0]*s, a[1]*s, a[2]*s)


@triton.jit
def _v(ptr, i, stride: tl.constexpr):
    return (tl.load(ptr+i), tl.load(ptr+i+stride), tl.load(ptr+i+2*stride))


@triton.jit
def _x(ptr, i):
    return (tl.load(ptr+3*i).to(tl.float64), tl.load(ptr+3*i+1).to(tl.float64),
            tl.load(ptr+3*i+2).to(tl.float64))


@triton.jit
def _elastic(X, E, bend, i, j, k, l):
    a, b, c, d = _x(X,i), _x(X,j), _x(X,k), _x(X,l)
    r0, r1 = tl.load(E+7), tl.load(E+8)
    stiff = tl.load(E+11)
    u, v = _sub(b,a), _sub(c,a)
    f = _sub(_mul(u,r0), _mul(v,-tl.load(E+9)))
    h = _sub(_mul(u,r1), _mul(v,-tl.load(E+10)))
    cr = _cross(f,h)
    dj = tl.sqrt(_dot(cr,cr))-tl.load(E+15)
    stretch = tl.load(E+16)*(stiff*(_dot(f,f)+_dot(h,h))+tl.load(E+14)*dj*dj)
    n1, n2 = _cross(v,_sub(d,a)), _cross(_sub(d,b),_sub(c,b))
    edge = _sub(d,c)
    sy = _dot(_cross(n1,n2),edge)/tl.maximum(tl.sqrt(_dot(edge,edge)),1.e-30)
    theta = libdevice.atan2(sy,_dot(n1,n2))-r1
    return 0.5*tl.where(bend, stiff*r0*theta*theta, stretch)


@triton.jit
def _shell(A,B,Elements,Forces,G,Delta,N:tl.constexpr,NE:tl.constexpr,FS:tl.constexpr):
    e = tl.program_id(0)*128+tl.arange(0,128)
    idx = tl.minimum(e,NE-1)
    el = Elements+17*idx
    bend = tl.load(el+4)==1
    i,j,k,l = tl.load(el),tl.load(el+1),tl.load(el+2),tl.load(el+3)
    l = tl.where(bend,l,0)
    ok = (e<NE)&((tl.load(el+6)&1)!=0)&(i>=0)&(j>=0)&(k>=0)&(l>=0)
    i,j,k,l = tl.where(ok,i,0),tl.where(ok,j,0),tl.where(ok,k,0),tl.where(ok,l,0)
    coef = el.to(tl.pointer_type(tl.float32))
    de = _elastic(B,coef,bend,i,j,k,l)-_elastic(A,coef,bend,i,j,k,l)
    tl.atomic_add(Delta,tl.sum(tl.where(ok,de,0.)).to(tl.float32))
    for corner in tl.static_range(4):
        vid = (i,j,k,l)[corner]
        for axis in tl.static_range(3):
            f = tl.load(Forces+(3*corner+axis)*FS+idx)
            tl.atomic_add(G+vid*3+axis,-f,mask=ok & (bend | (corner<3)))


@triton.jit
def _prox(x,n,ref,bound,mu,h,c,ct,w):
    # Eliminated normal multiplier with capped compliant shift.
    hn = _dot(n,h)
    lam = tl.maximum(hn,0.)
    tau = tl.maximum(.01*c,1.e-20)
    u = tau*lam - (_dot(n,x)-bound)
    p = tl.maximum(0.,tl.where(u<=2.*w,.5*u,u-w)/tau)
    normal = tl.where(u<=2.*w,tau*p*p,.5*tau*p*p+.5*w*w/tau)
    # Omit constants common to both endpoints. Freeze Coulomb radius.
    t = _sub(h,_mul(n,hn))
    dx = _sub(x,ref)
    slip = _sub(dx,_mul(n,_dot(dx,n)))
    tt = tl.maximum(.01*ct,1.e-20)
    q = _sub(_mul(t,tt),slip)
    # q = tt*t - slip has units of length. Project q/tt (force)
    # onto the incoming Coulomb disk, keeping q for the dual value.
    z = _mul(q,tl.minimum(1./tt,mu*lam/tl.maximum(tl.sqrt(_dot(q,q)),1.e-30)))
    merit = normal + _dot(q,z)-.5*tt*_dot(z,z)
    return merit, _sub(_mul(n,-p),z)


@triton.jit
def _vertices(A,B,I,S,Table,Active,Prior,C,T,G,Delta,N:tl.constexpr,P:tl.constexpr,
              DT:tl.constexpr,MASS:tl.constexpr,INERTIA:tl.constexpr,OLD:tl.constexpr,
              TH:tl.constexpr,WIDTH:tl.constexpr,PS:tl.constexpr):
    row = tl.program_id(0)*128+tl.arange(0,128)
    v = tl.minimum(row,N-1)
    a,b = _v(A,3*v,1),_v(B,3*v,1)
    dt = tl.load(S+tl.load(I+DT))
    m = tl.load(S+tl.load(I+MASS)+v)/(dt*dt)
    y = _v(S,tl.load(I+INERTIA)+3*v,1)
    ga,gb = _sub(a,y),_sub(b,y)
    de = .5*m*_dot(_sub(b,a),_sub(gb,_mul(ga,-1.)))
    grad = _mul(gb,m)
    for j in tl.static_range(3):
        tl.store(G+v*3+j,grad[j],mask=row<N)
    for plane in tl.static_range(P):
        at = plane*N+v
        tab = Table+plane*22
        n = _v(tab,0,1)
        ref = _v(S,tl.load(I+OLD)+3*v,1)
        bound = tl.load(tab+3)+tl.load(S+tl.load(I+TH)+v)
        mu = tl.load(tab+8)
        h = _v(Prior,at*PS,1)
        c = tl.load(C+at)
        ct = .5*(tl.load(T+2*at)+tl.load(T+2*at+1))
        w = tl.load(I+WIDTH).to(tl.float32,bitcast=True)
        va,_ = _prox(a,n,ref,bound,mu,h,c,ct,w)
        vb,g = _prox(b,n,ref,bound,mu,h,c,ct,w)
        ok = (tl.load(Active+at)!=0)&(c>0.)
        de += tl.where(ok,vb-va,0.)
        for j in tl.static_range(3):
            tl.atomic_add(G+v*3+j,g[j],mask=(row<N)&ok)
    tl.atomic_add(Delta,tl.sum(tl.where(row<N,de,0.)))


@triton.jit
def _mesh(A,B,I,Status,Rows,Keys,Ids,W,Data,State,C,T,Prior,OldKeys,G,Delta,
          N:tl.constexpr,CAP:tl.constexpr,WIDTH:tl.constexpr,SAVE:tl.constexpr):
    count = tl.minimum(tl.load(Status+1),CAP)
    for base in range(tl.program_id(0)*128,count,tl.num_programs(0)*128):
        row = base+tl.arange(0,128)
        slot = tl.load(Rows+row,row<count,-1)
        ok = (slot>=0)&(slot<CAP)
        s = tl.where(ok,slot,0)
        if SAVE:
            for j in tl.static_range(2):
                tl.store(OldKeys+j*CAP+s,tl.load(Keys+j*CAP+s),ok)
            for j in tl.static_range(3):
                tl.store(Prior+3*s+j,tl.load(State+8*s+j),ok)
        else:
            same = (tl.load(OldKeys+s)==tl.load(Keys+s))&(tl.load(OldKeys+CAP+s)==tl.load(Keys+CAP+s))
            h = _mul(_v(Prior,3*s,1),same.to(tl.float32))
            n = _v(State,8*s+4,1)
            ref = _v(Data,s,CAP)
            zero = tl.full((128,),0.,tl.float32)
            a = (zero,zero,zero)
            b = (zero,zero,zero)
            for j in tl.static_range(4):
                id = tl.load(Ids+s+j*CAP)
                wt = tl.where((id>=0)&(id<N),tl.load(W+s+j*CAP),0.)
                v = tl.maximum(0,tl.minimum(N-1,id))
                a = _sub(a,_mul(_v(A,3*v,1),-wt))
                b = _sub(b,_mul(_v(B,3*v,1),-wt))
            c = tl.load(C+s)
            ct = .5*(tl.load(T+2*s)+tl.load(T+2*s+1))
            w = tl.load(I+WIDTH).to(tl.float32,bitcast=True)
            mu,bound = tl.load(Data+s+12*CAP),tl.load(Data+s+15*CAP)
            va,_ = _prox(a,n,ref,bound,mu,h,c,ct,w)
            vb,g = _prox(b,n,ref,bound,mu,h,c,ct,w)
            episode = tl.load(State+8*s+7)
            ok = ok & (c>0)
            tl.atomic_add(Delta,tl.sum(tl.where(ok,episode*(vb-va),0.)))
            for j in tl.static_range(4):
                id = tl.load(Ids+s+j*CAP)
                wt = tl.load(W+s+j*CAP)*episode
                for k in tl.static_range(3):
                    tl.atomic_add(G+3*id+k,wt*g[k],mask=ok&(id>=0)&(id<N)&(wt!=0))


class ClothMerit:
    def __init__(self, owner):
        w,contact,p = owner.integration,owner.contact,owner.plane.data
        hist = contact.history
        view = torch.from_dlpack
        self.n = w.trial.shape[1]
        self.el = view(owner.assembly.local.plan.elements).view(torch.int32)
        self.forces = view(owner.assembly.data.forces)
        flags = self.el[:,6]
        if contact.area_enabled or ((flags & 6)!=0).any().item():
            raise ValueError("AL requires unweighted undamped standard shell elements")
        self.state = view(p.state)
        self.prior = torch.empty_like(self.state)
        self.plane = tuple(map(view,(w.integers,w.scalars,p.table,p.active))) + (
            self.prior,view(p.compliance),view(p.tangent_compliance))
        self.cap = hist.rows.shape[1]
        self.oldkeys = torch.empty_like(view(hist.keys))
        self.history = torch.zeros((self.cap,3),device=self.el.device)
        self.mesh = tuple(map(view,(w.integers,w.status,hist.rows,hist.keys,hist.ids,hist.weights,
                                    hist.data,hist.state,contact.compliance,contact.tangent_compliance))) + (
                                        self.history,self.oldkeys)
        self.g = torch.empty((self.n,3),device=self.el.device)
        self.delta = self.g.new_zeros(())
        assert all(x.is_contiguous() for x in (*self.mesh,*self.plane,self.el,self.state))
        assert self.el.shape[1]==17 and p.table.shape[2]==22 and self.forces.stride(1)==1

    def snapshot(self):
        self.prior.copy_(self.state)
        self.oldkeys.fill_(-1)
        _mesh[(32,)](self.g,self.g,*self.mesh,self.g,self.delta,self.n,self.cap,Field.mesh_width,True)

    def score(self,a,b):
        self.delta.zero_()
        _vertices[(triton.cdiv(self.n,128),)](a,b,*self.plane,self.g,self.delta,self.n,
            self.state.shape[0],Field.dt,Field.particle_mass,Field.inertia,Field.old_q,
            Field.collision_thickness,Field.plane_width,self.state.shape[2])
        _shell[(triton.cdiv(len(self.el),128),)](a,b,self.el,self.forces,self.g,self.delta,
            self.n,len(self.el),self.forces.stride(0))
        _mesh[(32,)](a,b,*self.mesh,self.g,self.delta,self.n,self.cap,Field.mesh_width,False)
        return self.delta,self.g
