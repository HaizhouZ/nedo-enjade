"""Spatial preconditioner on the free cloth mesh for post-evaluation FB gradients."""
import torch
import triton
import triton.language as tl


@triton.jit
def _jacobi(g,prev,ptr,col,y,n, FIRST:tl.constexpr, BLOCK:tl.constexpr):
    row=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    ok=row<n
    lo=tl.load(ptr+row,ok,0)
    hi=tl.load(ptr+row+1,ok,0)
    inv=1.0/(6.+(hi-lo).to(tl.float32))
    x0=6.*tl.load(g+row*3,ok,0.)
    x1=6.*tl.load(g+row*3+1,ok,0.)
    x2=6.*tl.load(g+row*3+2,ok,0.)
    if not FIRST:
        for t in range(0,tl.max(hi-lo,0)):
            mask=lo+t<hi
            j=tl.load(col+lo+t,mask,0)
            x0+=tl.load(prev+j*3,mask,0.)
            x1+=tl.load(prev+j*3+1,mask,0.)
            x2+=tl.load(prev+j*3+2,mask,0.)
    tl.store(y+row*3,x0*inv,ok)
    tl.store(y+row*3+1,x1*inv,ok)
    tl.store(y+row*3+2,x2*inv,ok)


@torch.no_grad()
def precondition(g,graph):
    """Three zero-start Jacobi iterations for (I + (D-A)/6) y = g."""
    assert g.shape[-1]==3 and g.dtype==torch.float32
    g=g.contiguous()
    n=g.numel()//3
    assert graph.row_ptr.numel()==n+1
    a,b=torch.empty_like(g),torch.empty_like(g)
    for i,(prev,out) in enumerate(((g,a),(a,b),(b,a))):
        _jacobi[(triton.cdiv(n,128),)](g,prev,graph.row_ptr,graph.neighbors,out,n,i==0,128)
    return a
