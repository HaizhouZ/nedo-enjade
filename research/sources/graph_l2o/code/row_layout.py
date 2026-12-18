"""Parallel enjade BSR row placement for the cloth matrix-vector product.

The training operator never runs the resident PCG partition sweep. Keep the
native numeric assembly, sorted columns, masks and reverse-reference pass.
Rows normally stay at stride S. Extra-long rows share an overflow segment
addressed by an exclusive scan. If that would waste too much space, pack
all rows. Neither path changes the order of blocks in a row.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def _sizes(deg,control,status,active,diagnostic,partial,n,S:tl.constexpr,B:tl.constexpr):
    p=tl.program_id(0)
    bad=tl.load(status+2)!=0
    if p==0:
        tl.store(active,0)
        if bad:
            tl.atomic_add(diagnostic,1)
    if (not bad) & ((tl.load(control+3)!=0)|(tl.load(control)<=1)):
        i=p*B+tl.arange(0,B)
        e=tl.load(deg+i,i<n,0)
        d=tl.where(e<0,~e,e)
        tl.store(partial+2*p,tl.sum(tl.where(d>S,d,0),0))
        tl.store(partial+2*p+1,tl.sum(d,0))

@triton.jit
def _rows(rows,deg,control,status,diagnostic,partial,n,cap,S:tl.constexpr,B:tl.constexpr,T:tl.constexpr):
    first=tl.load(control)<=1
    if (tl.load(status+2)==0) & ((tl.load(control+3)!=0)|first):
        p=tl.program_id(0)
        blocks=tl.cdiv(n,B)
        t=tl.arange(0,T)
        extra=tl.load(partial+2*t,t<blocks,0)
        compact=tl.sum(extra,0)+n*S>cap
        sizes=tl.where(compact,tl.load(partial+2*t+1,t<blocks,0),extra)
        prior=tl.sum(tl.where(t<p,sizes,0),0)
        i=p*B+tl.arange(0,B)
        e=tl.load(deg+i,i<n,0)
        d=tl.where(e<0,~e,e)
        packed=(d>S)|compact
        size=tl.where(packed,d,0)
        begin=tl.where(packed,tl.where(compact,0,n*S)+prior+tl.cumsum(size,0)-size,i*S)
        old=tl.load(rows+4*i,i<n,0)
        changed=first|(e<0)|(old!=begin)
        tl.store(deg+i,d,i<n)
        tl.store(rows+4*i,begin,i<n)
        tl.store(rows+4*i+1,begin+d,i<n)
        tl.store(rows+4*i+2,tl.where(packed,d,S),i<n)
        tl.store(rows+4*i+3,changed.to(tl.int32),i<n)
        if (p==0)&compact:
            if tl.sum(sizes,0)>cap:
                tl.atomic_add(diagnostic,1)

def install(owner):
    a=owner.assembly
    data=a.data
    assert not data.bodies and not a.indices_only
    view=torch.from_dlpack
    rows,deg,active,diag,ctrl,status=map(view,(data.rows,data.degrees,data.active,data.diagnostic,
                                           owner.contact.history.control,owner.integration.status))
    n=deg.numel()
    assert n*4+1==rows.numel() and n==data.soft
    cap=data.metadata.shape[0]
    B=512
    T=triton.cdiv(n,B)
    S=min(24,cap//n)
    scratch=torch.empty(2*T,dtype=torch.int32,device=deg.device)
    def run():
        _sizes[(T,)](deg,ctrl,status,active,diag,scratch,n,S,B)
        _rows[(T,)](rows,deg,ctrl,status,diag,scratch,n,cap,S,B,max(32,triton.next_power_of_2(T)))
    a.call_prefix=run
