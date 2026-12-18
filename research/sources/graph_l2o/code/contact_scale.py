"""Read existing local SOC derivatives. Use the symmetric square-root split only in the policy."""
import torch
import triton
import triton.language as tl

@triton.jit
def _magnitude(K,s):
    a=tl.full(s.shape,0.,tl.float32)
    for j in tl.static_range(9):
        v=tl.load(K+12*s+3+j)
        a+=v*v
    return tl.sqrt(a)

@triton.jit
def _mesh(Status,Rows,C,P,K,Out,N,CAP:tl.constexpr):
    count=tl.minimum(tl.load(Status+1),CAP)
    for off in range(128*tl.program_id(0),count,128*tl.num_programs(0)):
        i=off+tl.arange(0,128)
        slot=tl.load(Rows+i,i<count,-1)
        ok=(slot>=0)&(slot<CAP)
        s=tl.where(ok,slot,0)
        a=_magnitude(K,s)
        ok=ok&(tl.load(C+s)>0.)&(a>0.)
        for j in tl.static_range(4):
            idx=tl.load(P+20*s+j).to(tl.int32,bitcast=True)
            w=tl.load(P+20*s+4+j)
            tl.atomic_add(Out+idx,w*w*a,mask=ok&(idx>=0)&(idx<N)&(w!=0.))

@triton.jit
def _plane(Active,C,K,Out,N,Free):
    i=128*tl.program_id(0)+tl.arange(0,128)
    s=tl.program_id(1)*N+tl.minimum(i,N-1)
    ok=(i<Free)&(tl.load(Active+s)!=0)&(tl.load(C+s)>0.)
    if tl.sum(ok.to(tl.int32),0)>0:
        tl.atomic_add(Out+i,_magnitude(K,s),mask=ok)

def add_sensitivity(world,diag):
    # Fused meshes use squared barycentric weights, matching the diagonal of J^T K J.
    buf=diag.new_zeros((world.b,world.n,1))
    for j,op in enumerate(world.local.contacts.values()):
        status,rows,_,_,_,c,p=op.inputs
        _mesh[(32,)](status,rows,c,p,op.B,buf[j],world.n,op.cap)
        if op.p:
            _plane[(triton.cdiv(world.n,128),op.p)](op.plane[1],op.plane[3],op.pb,buf[j],op.N,world.n)
    return buf.index_select(0,world.sel)
