"""One mesh-contact dual correction after TRIAL and before enjade's native dual writeback."""
import torch, cutlass
from cutlass import cute
from cutlass.cute.runtime import from_dlpack
import cuda.bindings.driver as cuda
from enjade.contact.response import radial_tangent_response,project_recovered_force
from enjade.common.views import local_arrays
from enjade.common.math import dot
from enjade.common.fields import Field
from enjade.common import runtime as gpu

@cute.kernel
def sweep(X:cute.Tensor, status:cute.Tensor, rows:cute.Tensor, state:cute.Tensor,
          data:cute.Tensor, ct:cute.Tensor, pkt:cute.Tensor, inv:cute.Tensor,
          audit:cute.Tensor, cap:cutlass.Int32, nv:cutlass.Int32):
    start=cute.arch.block_idx()[0]*128+cute.arch.thread_idx()[0]
    for i in range(start,min(status[1],cap),128*64):
        r=rows[i]
        if r>=0 and r<cap:
            n,lam,slip,t=local_arrays(4)
            for k in cutlass.range_constexpr(3):
                n[k]=state[8*r+4+k]
                lam[k]=pkt[20*r+17+k]
                slip[k]=0.0
            for j in cutlass.range_constexpr(4):
                v=pkt[20*r+j].bitcast(cutlass.Int32)
                if v>=0 and v<nv:
                    for k in cutlass.range_constexpr(3):
                        slip[k]+=pkt[20*r+4+j]*X[3*v+k]
            for k in cutlass.range_constexpr(3):
                slip[k]-=data[cap*k+r]
            L=max(dot(n,lam),0.0)
            mu=data[cap*12+r]
            C=cute.make_rmem_tensor(cute.make_layout((2,)),cutlass.Float32)
            C[0],C[1]=ct[2*r],ct[2*r+1]
            H=cute.make_rmem_tensor(cute.make_layout((3,3)),cutlass.Float32)
            # Zero further primal displacement. Only the local FB force is needed.
            radial_tangent_response(n,slip,lam,C,mu,t,H,L,True,None,inv[0])
            project_recovered_force(n,mu,t,L)
            normal_leak=dot(n,t)
            for k in cutlass.range_constexpr(3):
                t[k]+=(L-normal_leak)*n[k]
                pkt[20*r+17+k]=t[k]
            audit[i]=abs(dot(n,t)-L)

@cute.jit
def launch(X:cute.Tensor,status:cute.Tensor,rows:cute.Tensor,state:cute.Tensor,
           data:cute.Tensor,ct:cute.Tensor,pkt:cute.Tensor,inv:cute.Tensor,
           audit:cute.Tensor,cap:cutlass.Int32,nv:cutlass.Int32,stream:cuda.CUstream):
    sweep(X,status,rows,state,data,ct,pkt,inv,audit,cap,nv).launch(
        grid=[64,1,1],block=[128,1,1],stream=stream)

def bind(x,status,rows,hist,data,ct,pkt,inv):
    cap=rows.numel()
    audit=x.new_zeros(cap)
    arrays=[x,status,rows,hist,data,ct,pkt,inv,audit]
    args=[from_dlpack(a.view(-1),assumed_align=4).mark_layout_dynamic(leading_dim=0) for a in arrays]
    kernel=cute.compile(launch,*args,cap,len(x),cuda.CUstream(gpu.current_stream().cuda_stream))
    def apply():
        kernel(*args,cap,len(x),cuda.CUstream(gpu.current_stream().cuda_stream))
    return apply,audit

def install(state):
    o,=state.owners
    op,=state.secants
    assert not op.p and not o.contact.area_enabled and o.contact.predictor_flags is None
    assert int(op.i[0,Field.contact_normal_form])==-2
    st,rows,_,hist,data,_,ct,pkt=op.inputs
    fn,audit=bind(op.x,st,rows,hist,data,ct,pkt,op.i.view(torch.float32)[0,Field.fb_inverse:])
    o.dual_calls=(fn,*o.dual_calls)
    return audit
