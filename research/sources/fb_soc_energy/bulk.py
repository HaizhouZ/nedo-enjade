"""Apply the native shell factors and contact stencils without forming BSR."""
from collections import OrderedDict
import torch,cutlass
from cutlass import cute,Int32,Float32
from cuda.bindings import driver
from enjade.common import runtime as gpu
from enjade.common.math import sym_index
from enjade.assembly.bsr.runtime import plane_diagonal,factor_add

@cute.kernel
def _pairs(pairs:cute.Tensor,offset:cute.Tensor,src:cute.Tensor,factors:cute.Tensor,nt:Int32,d:cute.Tensor,y:cute.Tensor,on:cute.Tensor):
    k=cute.arch.block_idx()[0]*128+cute.arch.thread_idx()[0]
    if k<cute.size(pairs,mode=[0]) and on[0]!=0:
        a,b=pairs[k,0],pairs[k,1]
        h=cute.make_rmem_tensor(cute.make_ordered_layout((3,3),order=(1,0)),Float32)
        h.fill(0.)
        for at in range(offset[k],offset[k+1]):
            c=src[at]
            factor_add(factors,c//16,c%16//4,c%4,h,nt,False)
        for i in cutlass.range_constexpr(3):
            u,w=Float32(0),Float32(0)
            for j in cutlass.range_constexpr(3):
                u+=h[i,j]*d[b,j,0]
                w+=h[j,i]*d[a,j,0]
            cute.arch.atomic_add(y.iterator+(3*a+i),u)
            if a!=b:
                cute.arch.atomic_add(y.iterator+(3*b+i),w)

from enjade.common.fields import Field
@cute.kernel
def _mass(I:cute.Tensor,S:cute.Tensor,Z:cute.Tensor,Y:cute.Tensor):
    i=cute.arch.block_idx()[0]*128+cute.arch.thread_idx()[0]
    if i<cute.size(Y,mode=[0]):
        dt=S[0,I[0,Field.dt]]
        m=S[0,I[0,Field.particle_mass]+i]/(dt*dt)
        for j in cutlass.range_constexpr(3):
            Y[i,j]=Z[i,j,0]*m
@cute.jit
def launch(I:cute.Tensor,S:cute.Tensor,pairs:cute.Tensor,offset:cute.Tensor,src:cute.Tensor,factors:cute.Tensor,Z:cute.Tensor,Y:cute.Tensor,on:cute.Tensor,nt:Int32,stream:driver.CUstream):
    _mass(I,S,Z,Y).launch(grid=[cute.ceil_div(cute.size(Y,mode=[0]),128),1,1],block=[128,1,1],stream=stream)
    _pairs(pairs,offset,src,factors,nt,Z,Y,on).launch(grid=[cute.ceil_div(cute.size(pairs,mode=[0]),128),1,1],block=[128,1,1],stream=stream)
_cache=OrderedDict()
class Bulk:
    def __init__(self,be,owners):
        self.calls={};self.y={};self.z={}
        for o in owners:
            a=o.assembly;m=a.material;w=o.integration
            N=w.positions.shape[1]
            y=gpu.empty((N,3),device=w.positions.device)
            z=gpu.empty((N,3,1),device=w.positions.device)
            self.y[o]=torch.from_dlpack(y);self.z[o]=torch.from_dlpack(z).view(N,3)
            ts=[(w.integers,1),(w.scalars,1),(m.pairs,1),(m.contributions,0),(m.sources,0),(a.data.factors,1),(z,2),(y,1),(be.flags[o][0][0],0)]
            key=tuple((tuple(t.shape),tuple(t.strides),str(t.dtype)) for t,_ in ts)
            args=tuple(t.as_cute(i) for t,i in ts)+(Int32(a.local.plan.tri_count),)
            if key not in _cache:
                _cache[key]=cute.compile(launch,*args,driver.CUstream(0))
                if len(_cache)>32:_cache.popitem(last=False)
            self.calls[o]=(_cache[key],args)
    def apply(self,o,out,z):
        fn,args=self.calls[o]
        fn(*args,driver.CUstream(gpu.current_stream().cuda_stream))

@cute.kernel
def _free(offset:cute.Tensor,inc:cute.Tensor,forces:cute.Tensor,I:cute.Tensor,S:cute.Tensor,X:cute.Tensor,R:cute.Tensor):
    v=cute.arch.block_idx()[0]*128+cute.arch.thread_idx()[0]
    if v<cute.size(R,mode=[0]):
        dt=S[0,I[0,Field.dt]]
        m=S[0,I[0,Field.particle_mass]+v]/(dt*dt)
        val=cute.make_rmem_tensor((3,),Float32)
        val.fill(0.)
        for at in range(offset[v],offset[v+1]):
            code=inc[at]
            for j in cutlass.range_constexpr(3):
                val[j]+=forces[3*(code%4)+j,code//4]
        for j in cutlass.range_constexpr(3):
            R[v,j]=m*(X[0,v,j]-S[0,I[0,Field.inertia]+3*v+j])-val[j]

@cute.jit
def free_launch(offset:cute.Tensor,inc:cute.Tensor,forces:cute.Tensor,I:cute.Tensor,S:cute.Tensor,X:cute.Tensor,R:cute.Tensor,stream:driver.CUstream):
    _free(offset,inc,forces,I,S,X,R).launch(grid=[cute.ceil_div(cute.size(R,mode=[0]),128),1,1],block=[128,1,1],stream=stream)

class Free:
    def __init__(self,o):
        w=o.integration;a=o.assembly;m=a.material
        self.buf=gpu.empty((w.positions.shape[1],3),device=w.positions.device)
        self.r=torch.from_dlpack(self.buf)
        ts=[(m.offsets,0),(m.incidence,0),(a.data.forces,1),(w.integers,1),(w.scalars,1),(w.trial,2),(self.buf,1)]
        key=('free',tuple((tuple(t.shape),tuple(t.strides),str(t.dtype)) for t,_ in ts))
        self.args=tuple(t.as_cute(i) for t,i in ts)
        if key not in _cache:
            _cache[key]=cute.compile(free_launch,*self.args,driver.CUstream(0))
            if len(_cache)>32:_cache.popitem(last=False)
        self.fn=_cache[key]
    def __call__(self):
        self.fn(*self.args,driver.CUstream(gpu.current_stream().cuda_stream))
