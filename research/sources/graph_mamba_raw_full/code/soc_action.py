"""Apply sum J^T sym(K) J d before the trial overwrites the SOC blocks.

K = -dF/dy is stored column-major in the last nine slots of a row.
J is frozen at presolve. Never symmetrize the actual multiplier recovery.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def _sym_action(K, s, active, x, y, z, FULL:tl.constexpr):
    p=K+12*s+3
    if FULL:
        return (tl.load(p+0,active,0.)*x+tl.load(p+3,active,0.)*y+tl.load(p+6,active,0.)*z,tl.load(p+1,active,0.)*x+tl.load(p+4,active,0.)*y+tl.load(p+7,active,0.)*z,tl.load(p+2,active,0.)*x+tl.load(p+5,active,0.)*y+tl.load(p+8,active,0.)*z)
    xx=tl.load(p,active,0.)
    xy=.5*(tl.load(p+1,active,0.)+tl.load(p+3,active,0.))
    xz=.5*(tl.load(p+2,active,0.)+tl.load(p+6,active,0.))
    yy=tl.load(p+4,active,0.)
    yz=.5*(tl.load(p+5,active,0.)+tl.load(p+7,active,0.))
    zz=tl.load(p+8,active,0.)
    return xx*x+xy*y+xz*z,xy*x+yy*y+yz*z,xz*x+yz*y+zz*z

@triton.jit
def _mesh(Status,Rows,C,P,K,D,A,Enable,N,CAP:tl.constexpr,FULL:tl.constexpr):
    count=tl.where(tl.load(Enable)!=0,tl.minimum(tl.load(Status+1),CAP),0)
    for off in range(tl.program_id(0)*128,count,tl.num_programs(0)*128):
        lane=off+tl.arange(0,128)
        slot=tl.load(Rows+lane,lane<count,-1)
        ok=(slot>=0)&(slot<CAP)
        s=tl.where(ok,slot,0)
        ok=ok&(tl.load(C+s,ok,0.)>0.)
        x=tl.full((128,),0.,tl.float32)
        y=tl.full((128,),0.,tl.float32)
        z=tl.full((128,),0.,tl.float32)
        for j in tl.static_range(4):
            i=tl.load(P+20*s+j).to(tl.int32,bitcast=True)
            live=ok&(i>=0)&(i<N)
            w=tl.load(P+20*s+4+j,live,0.)
            x+=w*tl.load(D+3*i,live,0.)
            y+=w*tl.load(D+3*i+1,live,0.)
            z+=w*tl.load(D+3*i+2,live,0.)
        v=_sym_action(K,s,ok,x,y,z,FULL)
        for j in tl.static_range(4):
            i=tl.load(P+20*s+j).to(tl.int32,bitcast=True)
            w=tl.load(P+20*s+4+j)
            live=ok&(i>=0)&(i<N)&(w!=0.)
            for k in tl.static_range(3):
                tl.atomic_add(A+3*i+k,w*v[k],mask=live)

@triton.jit
def _plane(Active,C,K,D,A,Enable,N,Free,FULL:tl.constexpr):
    i=128*tl.program_id(0)+tl.arange(0,128)
    s=tl.program_id(1)*N+i
    live=(i<Free)&(tl.load(Enable)!=0)
    ok=live&(tl.load(Active+s,live,0)!=0)&(tl.load(C+s,live,0.)>0.)
    if tl.sum(ok.to(tl.int32),0)>0:
        x=tl.load(D+3*i,ok,0.)
        y=tl.load(D+3*i+1,ok,0.)
        z=tl.load(D+3*i+2,ok,0.)
        v=_sym_action(K,s,ok,x,y,z,FULL)
        for k in tl.static_range(3):
            tl.atomic_add(A+3*i+k,v[k],mask=ok)

@torch.no_grad()
def add_contact_action(op,d,ad,enabled,full=False):
    assert d.is_contiguous() and ad.is_contiguous()
    status,rows,_,_,_,c,p=op.inputs
    _mesh[(32,)](status,rows,c,p,op.B,d,ad,enabled,op.n,op.cap,full)
    if op.p:
        _plane[(triton.cdiv(op.n,128),op.p)](op.plane[1],op.plane[3],op.pb,d,ad,enabled,op.N,op.n,full)
