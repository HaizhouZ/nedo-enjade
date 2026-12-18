"""Reduce enjade's trial shell forces and evaluate their incremental potential."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from enjade.common.fields import Field


@triton.jit
def _vertices(X, TARGET, MASS, DT, OFFSETS, INCIDENCE, FORCES, GRAD, SUMS,
              N, FREE, FORCE_STRIDE, B: tl.constexpr, ENERGY: tl.constexpr=True):
    row = tl.program_id(0) * B + tl.arange(0, B)
    i = tl.minimum(row, N-1)
    lo = tl.load(OFFSETS+i)
    hi = tl.load(OFFSETS+i+1)
    m = tl.load(MASS+i) / (tl.load(DT)*tl.load(DT))
    energy = tl.full((B,), 0., tl.float32)
    if not ENERGY:
        x = m*(tl.load(X+3*i)-tl.load(TARGET+3*i))
        y = m*(tl.load(X+3*i+1)-tl.load(TARGET+3*i+1))
        z = m*(tl.load(X+3*i+2)-tl.load(TARGET+3*i+2))
        for j in range(tl.max(hi-lo, 0)):
            valid = lo+j<hi
            code = tl.load(INCIDENCE+lo+j,valid,0)
            addr = FORCES+3*(code%4)*FORCE_STRIDE+code//4
            x -= tl.load(addr,valid,0.)
            y -= tl.load(addr+FORCE_STRIDE,valid,0.)
            z -= tl.load(addr+2*FORCE_STRIDE,valid,0.)
        tl.store(GRAD+3*i,x,row<N)
        tl.store(GRAD+3*i+1,y,row<N)
        tl.store(GRAD+3*i+2,z,row<N)
        return
    for axis in tl.static_range(3):
        dx = tl.load(X+3*i+axis)-tl.load(TARGET+3*i+axis)
        grad = m*dx
        for j in range(tl.max(hi-lo, 0)):
            code = tl.load(INCIDENCE+lo+j, lo+j<hi, 0)
            grad -= tl.load(FORCES+(3*(code%4)+axis)*FORCE_STRIDE+code//4, lo+j<hi, 0.)
        tl.store(GRAD+3*i+axis, grad, row<N)
        if ENERGY:
            energy += .5*m*dx*dx
    if ENERGY:
        tl.store(SUMS+tl.program_id(0), tl.sum(tl.where(row<FREE, energy, 0.), 0))


@triton.jit
def _dot(a,b):
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]


@triton.jit
def _cross(a,b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


@triton.jit
def _shell_values(TABLE, F, X, PRIOR, DT, SUMS, START, END, STRIDE, HINGE: tl.constexpr, B: tl.constexpr):
    row = START + tl.program_id(0)*B + tl.arange(0,B)
    i = tl.minimum(row, END-1)
    packet = TABLE+17*i
    flags = tl.load(packet+6)
    active = (row<END) & ((flags&1)!=0)
    prior = tl.load(packet+5)
    dt = tl.load(DT)
    # F contains enjade's trial deformation columns or scaled hinge normals.
    a = (tl.load(F+i), tl.load(F+STRIDE+i), tl.load(F+2*STRIDE+i))
    b = (tl.load(F+3*STRIDE+i), tl.load(F+4*STRIDE+i), tl.load(F+5*STRIDE+i))
    if HINGE:
        v2 = tl.maximum(tl.load(packet+2),0)
        v3 = tl.maximum(tl.load(packet+3),0)
        edge = (tl.load(X+3*v3)-tl.load(X+3*v2),
                tl.load(X+3*v3+1)-tl.load(X+3*v2+1),
                tl.load(X+3*v3+2)-tl.load(X+3*v2+2))
        active &= (_dot(a,a)>0) & (_dot(b,b)>0)
        sine = _dot(_cross(a,b),edge)*tl.rsqrt(tl.maximum(_dot(edge,edge),1.e-30))
        theta = libdevice.atan2(sine,_dot(a,b))
        angle = theta-tl.load(packet+8).to(tl.float32,bitcast=True)
        delta = angle-tl.load(PRIOR+2*prior)
        delta = tl.where(delta>3.14159265359,delta-6.28318530718,
                         tl.where(delta< -3.14159265359,delta+6.28318530718,delta))
        valid = tl.load(PRIOR+2*prior+1).to(tl.int32,bitcast=True)!=0
        visc = tl.where(valid & ((flags&2)!=0),tl.load(packet+12).to(tl.float32,bitcast=True)/dt,0.)
        stiff = tl.load(packet+11).to(tl.float32,bitcast=True)
        value = .5*tl.load(packet+7).to(tl.float32,bitcast=True)*(stiff*angle*angle+visc*delta*delta)
    else:
        aa,ab,bb = _dot(a,a),_dot(a,b),_dot(b,b)
        det = _dot(_cross(a,b),_cross(a,b))
        area = tl.sqrt(tl.maximum(det,1.e-20))
        mu = tl.load(packet+11).to(tl.float32,bitcast=True)
        stiffness = tl.load(packet+14).to(tl.float32,bitcast=True)
        alpha = tl.load(packet+15).to(tl.float32,bitcast=True)
        # Subtract the constant at F^T F = I. Extend linearly in det below
        # enjade's clamped area so the derivative still matches the native force.
        elastic = .5*mu*(aa+bb-2.)+.5*stiffness*(area-1.)*(area+1.-2.*alpha)
        elastic += tl.minimum(det-1.e-20,0.)*stiffness*(area-alpha)/ (2.*area)
        da = aa-(1.+tl.load(PRIOR+4*prior))
        db = bb-(1.+tl.load(PRIOR+4*prior+2))
        dab = ab-tl.load(PRIOR+4*prior+1)
        visc = tl.where((flags&2)!=0,tl.load(packet+13).to(tl.float32,bitcast=True)/dt,0.)
        value = tl.load(packet+16).to(tl.float32,bitcast=True)*(elastic+.5*visc*(da*da+2.*dab*dab+db*db))
    tl.store(SUMS+tl.program_id(0),tl.sum(tl.where(active,value,0.),0))


class ClothBulkEnergy:
    def __init__(self, owner, x, n):
        w, assembly = owner.integration, owner.assembly
        view = torch.from_dlpack
        table = view(assembly.local.plan.elements).view(torch.int32)
        self.triangles = assembly.local.plan.tri_count
        if ((table[:self.triangles,6]&5)==5).any().item():
            raise ValueError("This energy implements the native unprojected shell material")
        self.table = table
        self.factors = view(assembly.data.factors)
        self.forces = view(assembly.data.forces)
        self.offsets = view(assembly.material.offsets)
        self.incidence = view(assembly.material.incidence)
        self.priors = [view(assembly.local.prior0),view(assembly.local.prior1)]
        scalars = view(w.scalars)[0]
        indices = view(w.integers)[0]
        self.dt = scalars[int(indices[Field.dt])].reshape(1)
        mass = int(indices[Field.particle_mass])
        target = int(indices[Field.inertia])
        self.mass = scalars[mass:mass+len(x),None]
        self.target = scalars[target:target+3*len(x)].view_as(x)
        self.x, self.n = x,n
        self.r = torch.empty_like(x)
        self.value = x.new_zeros(())
        sizes = [len(x),self.triangles,len(table)-self.triangles]
        self.partials = x.new_empty(sum(triton.cdiv(k,128) for k in sizes))
        self.parts = self.partials.split([triton.cdiv(k,128) for k in sizes])
        assert self.forces.stride(1)==self.factors.stride(1)==1
        assert all(t.is_contiguous() for t in (x,table,self.offsets,self.incidence,*self.priors))

    def force_only(self):
        _vertices[(len(self.parts[0]),)](self.x,self.target,self.mass,self.dt,self.offsets,
            self.incidence,self.forces,self.r,self.parts[0],len(self.x),self.n,self.forces.stride(0),128,False)

    def __call__(self):
        _vertices[(len(self.parts[0]),)](self.x,self.target,self.mass,self.dt,self.offsets,
            self.incidence,self.forces,self.r,self.parts[0],len(self.x),self.n,self.forces.stride(0),128)
        for index,(start,end) in enumerate(((0,self.triangles),(self.triangles,len(self.table)))):
            if end>start:
                parts=self.parts[index+1]
                _shell_values[(len(parts),)](self.table,self.factors,self.x,self.priors[index],
                    self.dt,parts,start,end,self.factors.stride(0),bool(index),128)
        torch.sum(self.partials,dim=0,out=self.value)
