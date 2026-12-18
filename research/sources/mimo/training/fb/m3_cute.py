"""One warp per 16 channels. BF16 rank contractions with FP32 accumulation."""
from functools import lru_cache
import torch
import cutlass
from cutlass import cute, Float32, Int32
from cutlass.cutlass_dsl import T,dsl_user_op
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cuda.bindings import driver

@dsl_user_op
def _mma(a,b,c,d,e,f,*,loc=None,ip=None):
    vals=[Float32(v).ir_value(loc=loc,ip=ip) for v in (a,b,c,d,e,f)]
    result=llvm.inline_asm(ir.Type.parse("!llvm.struct<(f32,f32,f32,f32)>"),vals,
        """{ .reg .b32 a0,a1,b0;
        cvt.rn.bf16x2.f32 a0,$5,$4;
        cvt.rn.bf16x2.f32 a1,$7,$6;
        cvt.rn.bf16x2.f32 b0,$9,$8;
        mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 {$0,$1,$2,$3},{a0,a1},{b0},{0f00000000,0f00000000,0f00000000,0f00000000};
        }""","=f,=f,=f,=f,f,f,f,f,f,f",has_side_effects=False,asm_dialect=0,loc=loc,ip=ip)
    return tuple(Float32(llvm.extractvalue(T.f32(),result,[i])) for i in range(4))

@cute.kernel
def _run(X:cute.Tensor,Z:cute.Tensor,B:cute.Tensor,C:cute.Tensor,A:cute.Tensor,L:cute.Tensor,Q:cute.Tensor,P:cute.Tensor,K:cute.Tensor,V:cute.Tensor,W:cute.Tensor,F:cute.Tensor,O:cute.Tensor,D:cute.Tensor,Y:cute.Tensor,S:cute.Tensor,read:cutlass.Constexpr):
    lane,_,_=cute.arch.thread_idx()
    block,_,_=cute.arch.block_idx()
    i=block//2
    h=i%3
    g=lane//4
    sub=lane%4
    rank=(sub%2)*2
    p=(block%2)*16+g
    j=i*16+rank*4+g%4
    k0,k1=Float32(0),Float32(0)
    v0,v1=Float32(0),Float32(0)
    if sub<2:
        v0,v1=X[i*32+p],X[i*32+p+8]
        if g<4:
            k0,k1=B[j],B[j+4]
    else:
        v0,v1=V[i*32+p],V[i*32+p+8]
        if g>=4:
            k0,k1=K[j],K[j+4]
    wi=h*128+rank*32+p
    acc=_mma(v0*W[wi],v0*W[wi+32],v1*W[wi+8],v1*W[wi+40],k0,k1)
    for r in cutlass.range_constexpr(2):
        col=p+r*8
        si=i*128+col*4+rank
        y=Float32(0)
        for m in cutlass.range_constexpr(2):
            val=acc[2*r+m]
            other=cute.arch.shuffle_sync_bfly(val,2)
            u,zv=val,other
            if sub>=2:
                u,zv=other,val
            s=P[si+m]*A[i]+u*L[i]+zv*Q[i]
            if sub<2:
                S[si+m]=s
            if cutlass.const_expr(read):
                y+=s*C[i*16+sub*4+rank+m]
                y+=cute.arch.shuffle_sync_bfly(s,1)*C[i*16+sub*4+(2-rank)+m]
        if cutlass.const_expr(read):
            ix=i*32+col
            ip=h*128+sub*32+col
            t=Z[ix]*F[ip]
            y=(y+D[h]*X[ix]*W[ip])*O[ip]*t/(Float32(1)+cute.math.exp(-t,fastmath=True))
            y+=cute.arch.shuffle_sync_bfly(y,1)
            y+=cute.arch.shuffle_sync_bfly(y,2)
            if sub==0:
                Y[ix]=y

@cute.jit
def _launch(X:cute.Tensor,Z:cute.Tensor,B:cute.Tensor,C:cute.Tensor,A:cute.Tensor,L:cute.Tensor,Q:cute.Tensor,P:cute.Tensor,K:cute.Tensor,V:cute.Tensor,W:cute.Tensor,F:cute.Tensor,O:cute.Tensor,D:cute.Tensor,Y:cute.Tensor,S:cute.Tensor,n:Int32,read:cutlass.Constexpr,stream:driver.CUstream):
    _run(X,Z,B,C,A,L,Q,P,K,V,W,F,O,D,Y,S,read).launch(grid=[n*2,1,1],block=[32,1,1],stream=stream)

@lru_cache(None)
def build(read):
    fake=[cute.runtime.make_fake_compact_tensor(Float32,(cute.sym_int(),)) for _ in range(16)]
    return cute.compile(_launch,*fake,Int32(3),read,cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),options="--enable-tvm-ffi")

@torch.library.custom_op("nedo_m3::warp",mutates_args=())
def warp(xs:list[torch.Tensor],read:bool)->tuple[torch.Tensor,torch.Tensor]:
    y=torch.empty_like(xs[0]) if read else xs[0].new_empty(1)
    s=torch.empty_like(xs[7])
    build(read)(*(t.view(-1) for t in (*xs,y,s)),xs[0].shape[0]*3)
    return y,s

@warp.register_fake
def fake(xs,read):
    return (torch.empty_like(xs[0]) if read else xs[0].new_empty(1)),torch.empty_like(xs[7])
