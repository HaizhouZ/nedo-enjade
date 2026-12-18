"""Absolute row sum of the frozen symmetric free-free operator, from enjade packed BSR."""
import torch
import triton
import triton.language as tl

@triton.jit
def _sum(rows,meta,coef,local,ok,out,N,MS:tl.constexpr,LS:tl.constexpr):
    i=tl.program_id(0)
    a=tl.arange(0,4)
    good=tl.load(ok)!=0
    start=tl.where(good,tl.load(rows+4*i),0)
    end=tl.where(good,tl.load(rows+4*i+1),0)
    lanes=tl.arange(0,16)
    acc=tl.full((4,16),0.,tl.float32)
    for first in range(start,end,16):
        slot=first+lanes
        j=tl.load(meta+slot*MS,slot<end,-1)
        ref=tl.load(meta+slot*MS+1,slot<end,0)
        for b in tl.static_range(3):
            low=tl.minimum(a,b)
            high=tl.maximum(a,b)
            off=tl.where((ref[None,:]&1)!=0,3*b+a[:,None],3*a[:,None]+b)
            off=tl.where((ref[None,:]&2)!=0,(3*low-low*(low+1)//2+high)[:,None],off)
            x=tl.load(coef+(ref[None,:]>>2)+off,(a[:,None]<3)&(j[None,:]>=0)&(j[None,:]<N),0.)
            acc+=tl.abs(x)
    scale=tl.sum(acc,1)
    for b in tl.static_range(3):
        scale+=tl.abs(tl.load(local+(3*i+a)*LS+3+b,(a<3)&good,0.))
    tl.store(out+3*i+a,scale,a<3)

def rowscale(views,n,ok):
    rows,meta,coef,local=views
    out=local.new_empty(n,3)
    _sum[(n,)](rows,meta,coef,local,ok,out,n,meta.stride(0),local.stride(0),num_warps=1)
    return out
