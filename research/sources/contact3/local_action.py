"""Apply the native shell factors and contact stencils without forming BSR."""
from collections import OrderedDict
import torch,cutlass
from cutlass import cute,Int32,Float32
from cuda.bindings import driver
from enjade.common import runtime as gpu
from enjade.common.math import sym_index
from enjade.assembly.bsr.runtime import plane_diagonal,factor_add

@cute.kernel
def _mass(integers:cute.Tensor,scalars:cute.Tensor,pos:cute.Tensor,tab:cute.Tensor,active:cute.Tensor,state:cute.Tensor,depth:cute.Tensor,tan:cute.Tensor,comp:cute.Tensor,dt:Float32,d:cute.Tensor,y:cute.Tensor,on:cute.Tensor):
    v=cute.arch.block_idx()[0]*128+cute.arch.thread_idx()[0]
    if v<cute.size(y,mode=[0]):
        h=cute.make_rmem_tensor((3,3),Float32)
        h.fill(0.)
        f=cute.make_rmem_tensor((1,),Float32)
        for i in cutlass.range_constexpr(3):
            val=Float32(0)
            if on[0]!=0:
                plane_diagonal(integers,scalars,pos,tab,active,state,depth,tan,comp,v,i,h,f,dt)
                for j in cutlass.range_constexpr(3):
                    val+=h[i,j]*d[v,j,0]
            y[v,i]=val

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

@cute.kernel
def _contacts(status:cute.Tensor,rows:cute.Tensor,x:cute.Tensor,d:cute.Tensor,y:cute.Tensor,on:cute.Tensor):
    k=cute.arch.block_idx()[0]*128+cute.arch.thread_idx()[0]
    if k<status[0,1] and k<cute.size(rows,mode=[1]) and on[0]!=0:
        s=rows[0,k]
        if s>=0 and s<cute.size(x,mode=[1]):
            u=cute.make_rmem_tensor((3,),Float32)
            u.fill(0.)
            for c in cutlass.range_constexpr(4):
                v=x[0,s,c].bitcast(Int32)
                if v>=0 and v<cute.size(y,mode=[0]):
                    for j in cutlass.range_constexpr(3):
                        u[j]+=x[0,s,4+c]*d[v,j,0]
            for i in cutlass.range_constexpr(3):
                val=Float32(0)
                for j in cutlass.range_constexpr(3):
                    val+=x[0,s,11+sym_index(i,j,3)]*u[j]
                for c in cutlass.range_constexpr(4):
                    v=x[0,s,c].bitcast(Int32)
                    if v>=0 and v<cute.size(y,mode=[0]):
                        cute.arch.atomic_add(y.iterator+(3*v+i),x[0,s,4+c]*val)

@cute.jit
def _launch(integers:cute.Tensor,scalars:cute.Tensor,pos:cute.Tensor,tab:cute.Tensor,active:cute.Tensor,state:cute.Tensor,depth:cute.Tensor,tan:cute.Tensor,comp:cute.Tensor,pairs:cute.Tensor,offset:cute.Tensor,src:cute.Tensor,factors:cute.Tensor,status:cute.Tensor,rows:cute.Tensor,x:cute.Tensor,d:cute.Tensor,y:cute.Tensor,on:cute.Tensor,dt:Float32,nt:Int32,stream:driver.CUstream):
    _mass(integers,scalars,pos,tab,active,state,depth,tan,comp,dt,d,y,on).launch(grid=[cute.ceil_div(cute.size(y,mode=[0]),128),1,1],block=[128,1,1],stream=stream)
    _pairs(pairs,offset,src,factors,nt,d,y,on).launch(grid=[cute.ceil_div(cute.size(pairs,mode=[0]),128),1,1],block=[128,1,1],stream=stream)
    _contacts(status,rows,x,d,y,on).launch(grid=[cute.ceil_div(cute.size(rows,mode=[1]),128),1,1],block=[128,1,1],stream=stream)

_cache=OrderedDict()
class LocalAction:
    def __init__(self,be,owners):
        self.calls={}
        self.y=[]
        for o in owners:
            a=o.assembly
            p=o.plane.data
            m=a.material
            w=o.integration
            y=gpu.empty((w.positions.shape[1],3),device=w.positions.device)
            self.y.append(torch.from_dlpack(y))
            ts=[(w.integers,1),(w.scalars,1),(w.positions,2),(p.table,2),(p.active,2),(p.state,3),(p.depth,2),(p.tangent_compliance,3),(p.compliance,2),(m.pairs,1),(m.contributions,0),(m.sources,0),(a.data.factors,1),(w.status,1),(o.contact.history.rows,1),(a.contact_inputs,2),(a.data.displacement,2),(y,1),(be.flags[o][0][0],0)]
            key=tuple((tuple(t.shape),tuple(t.strides),str(t.dtype)) for t,_ in ts)
            args=tuple(t.as_cute(i) for t,i in ts)+(Float32(a.initial_dt),Int32(a.local.plan.tri_count))
            if key not in _cache:
                _cache[key]=cute.compile(_launch,*args,driver.CUstream(0))
                if len(_cache)>16:_cache.popitem(last=False)
            self.calls[o]=(_cache[key],args)
    def __call__(self,o):
        fn,args=self.calls[o]
        fn(*args,driver.CUstream(gpu.current_stream().cuda_stream))
