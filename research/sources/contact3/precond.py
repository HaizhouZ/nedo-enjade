"""Solve two local systems with the same current SPD block, no gradient path."""
import triton
import triton.language as tl
import torch

@triton.jit
def _solve(D,G,P,X,Y,N,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    m=i<N
    a=tl.load(D+6*i,m,1.).to(tl.float64)
    b=tl.load(D+6*i+1,m,0.).to(tl.float64)
    c=tl.load(D+6*i+2,m,0.).to(tl.float64)
    d=tl.load(D+6*i+3,m,1.).to(tl.float64)
    e=tl.load(D+6*i+4,m,0.).to(tl.float64)
    f=tl.load(D+6*i+5,m,1.).to(tl.float64)
    l=b/a
    h=c/a
    q=d-l*b
    r=e-h*b
    u=r/q
    t=f-h*c-u*r
    for k in tl.static_range(2):
        A=G if k==0 else P
        Z=X if k==0 else Y
        v=tl.load(A+3*i,m,0.).to(tl.float64)
        w=tl.load(A+3*i+1,m,0.).to(tl.float64)-l*v
        z=(tl.load(A+3*i+2,m,0.).to(tl.float64)-h*v-u*w)/t
        y=w/q-u*z
        x=v/a-l*y-h*z
        tl.store(Z+3*i,x,m)
        tl.store(Z+3*i+1,y,m)
        tl.store(Z+3*i+2,z,m)

def solve_pair(blocks,grad,prev):
    assert blocks.is_contiguous() and grad.is_contiguous() and prev.is_contiguous()
    x=torch.empty_like(grad);y=torch.empty_like(prev)
    n=grad.numel()//3
    _solve[(triton.cdiv(n,128),)](blocks,grad,prev,x,y,n,128)
    return x,y
