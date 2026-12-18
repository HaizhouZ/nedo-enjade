"""Apply the native shell factors and contact stencils without forming BSR."""
from collections import OrderedDict
import torch,cutlass
from cutlass import cute,Int32,Float32
from cuda.bindings import driver
from enjade.common import runtime as gpu
from enjade.common.math import sym_index
from enjade.assembly.bsr.runtime import plane_diagonal,factor_add

@cute.kernel
def _blocks(pairs:cute.Tensor,offset:cute.Tensor,src:cute.Tensor,factors:cute.Tensor,nt:Int32,y:cute.Tensor):
    k=cute.arch.block_idx()[0]*128+cute.arch.thread_idx()[0]
    if k<cute.size(pairs,mode=[0]):
        a,b=pairs[k,0],pairs[k,1]
        h=cute.make_rmem_tensor(cute.make_ordered_layout((3,3),order=(1,0)),Float32)
        h.fill(0.)
        for at in range(offset[k],offset[k+1]):
            c=src[at]
            factor_add(factors,c//16,c%16//4,c%4,h,nt,False)

        for i in cutlass.range_constexpr(3):
            for j in cutlass.range_constexpr(3):
                y[k,i,j]=h[i,j]
@cute.jit
def export(pairs:cute.Tensor,offset:cute.Tensor,src:cute.Tensor,factors:cute.Tensor,nt:Int32,Y:cute.Tensor,stream:driver.CUstream):
    _blocks(pairs,offset,src,factors,nt,Y).launch(grid=[cute.ceil_div(cute.size(pairs,mode=[0]),128),1,1],block=[128,1,1],stream=stream)
class Dump:
 def __init__(self,o,state,n):
    self.o=o; self.s=state; self.n=n
    a=o.assembly;m=a.material
    self.pairs=torch.from_dlpack(m.pairs)
    self.buf=gpu.empty((self.pairs.shape[0],3,3),device=o.integration.positions.device)
    self.blocks=torch.from_dlpack(self.buf)
    self.args=(m.pairs.as_cute(1),m.contributions.as_cute(0),m.sources.as_cute(0),a.data.factors.as_cute(1),Int32(a.local.plan.tri_count),self.buf.as_cute(2))
    self.fn=cute.compile(export,*self.args,driver.CUstream(0))
 def save(self,k,j,stats):
    import numpy as np
    from pathlib import Path
    self.fn(*self.args,driver.CUstream(gpu.current_stream().cuda_stream))
    o=self.o;op=self.s.local.contacts[o];n=self.n
    status,rows,keys,state,data,c,P=op.inputs
    ix=rows[0,:status[0,1].item()].long();ix=ix[ix>=0];ix=ix[c[0,ix]>0]
    pkt=P[0,ix]
    cpu=lambda x:x.contiguous().cpu().numpy()
    probe=torch.sin(torch.arange(op.x.numel(),device='cuda').view_as(op.x).float())
    probe[n:]=0
    bulk=self.s.local.bulk
    bulk.z[o].copy_(probe);bulk.apply(o,bulk.y[o],bulk.z[o])
    path=Path(f'energy/{k}_{j}.npz')
    with open(path.with_suffix('.tmp'),'wb') as f:
        np.savez(f,pairs=cpu(self.pairs),blocks=cpu(self.blocks),probe=cpu(probe[:n]),action=cpu(bulk.y[o][:n]),diag=cpu(op.diag[:n]),rhs=cpu(op.rhs[:n]),cond=cpu(self.s.force()[0]),pos=cpu(op.x[:n]),ids=cpu(pkt[:,:4].contiguous().view(torch.int32)),wt=cpu(pkt[:,4:8]),K=cpu(op.B[ix,3:].reshape(-1,3,3).transpose(1,2)),stats=cpu(stats))
    path.with_suffix('.tmp').replace(path)
