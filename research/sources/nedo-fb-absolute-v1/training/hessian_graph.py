"""Read enjade's pre-update BSR operator and retain the whitened edges for backward."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from torch.autograd.function import once_differentiable


@triton.jit
def _whiten(ptrs, active, free, W, counts, N: tl.constexpr, BLOCK: tl.constexpr):
    b = tl.program_id(1)
    j = tl.program_id(0)*BLOCK + tl.arange(0,BLOCK)
    i = b*N+j
    valid = (j<N) & (tl.load(active+b)!=0)
    row = tl.load(free+j,valid,0)
    r = tl.load(ptrs+4*b).to(tl.pointer_type(tl.int32))
    diag = tl.load(ptrs+4*b+3).to(tl.pointer_type(tl.float32))
    degree = tl.load(r+4*row+1,valid,0)-tl.load(r+4*row,valid,0)
    tl.store(counts+i+1,degree,j<N)
    # D is stored next to the inverse preconditioner. Form its symmetric
    # inverse square root via the characteristic polynomial of sqrt(D).
    d=diag+row*18+3
    a=tl.load(d,valid,1.).to(tl.float64)
    e=tl.load(d+7,valid,1.).to(tl.float64)
    h=tl.load(d+14,valid,1.).to(tl.float64)
    x=tl.load(d+1,valid,0.).to(tl.float64)
    y=tl.load(d+2,valid,0.).to(tl.float64)
    z=tl.load(d+8,valid,0.).to(tl.float64)
    mid=(a+e+h)/3.
    u=a-mid
    v=e-mid
    w=h-mid
    p=tl.sqrt((u*u+v*v+w*w+2*(x*x+y*y+z*z))/6.)
    det=u*v*w+2*x*y*z-u*z*z-v*y*y-w*x*x
    theta=libdevice.acos(tl.maximum(-1.,tl.minimum(1.,det/tl.maximum(2*p*p*p,1e-30))))/3.
    big=mid+2*p*libdevice.cos(theta)
    small=mid+2*p*libdevice.cos(theta+2.0943951023931953)
    floor=tl.maximum(1e-20,mid*1.e-10)
    l=tl.sqrt(tl.maximum(big,floor))
    m=tl.sqrt(tl.maximum(3*mid-big-small,floor))
    n=tl.sqrt(tl.maximum(small,floor))
    s=l+m+n
    t=l*m+m*n+n*l
    q=l*m*n/s
    # (D+tI) (sD+lmn I)^-1 = (I+(t-q)(D+qI)^-1)/s
    a+=q
    e+=q
    h+=q
    k=(t-q)/(s*tl.maximum(a*e*h+2*x*y*z-a*z*z-e*y*y-h*x*x,1.e-35))
    tl.store(W+6*i,1./s+k*(e*h-z*z),j<N)
    tl.store(W+6*i+1,k*(y*z-x*h),j<N)
    tl.store(W+6*i+2,k*(x*z-e*y),j<N)
    tl.store(W+6*i+3,1./s+k*(a*h-y*y),j<N)
    tl.store(W+6*i+4,k*(x*y-a*z),j<N)
    tl.store(W+6*i+5,1./s+k*(a*e-x*x),j<N)


@triton.jit
def _read(C,ref,ok,a:tl.constexpr,b:tl.constexpr):
    lo:tl.constexpr = min(a,b)
    hi:tl.constexpr = max(a,b)
    off=tl.where((ref&2)!=0,lo*3-lo*(lo+1)//2+hi,tl.where((ref&1)!=0,3*b+a,3*a+b))
    return tl.load(C+(ref>>2)+off,ok,0.)


@triton.jit
def _pack(ptrs,free,remap,W,offsets,cols,weights,overflow,N:tl.constexpr,CAP:tl.constexpr):
    i=tl.program_id(0)
    b=i//N
    start=tl.load(offsets+i)
    end=tl.load(offsets+i+1)
    if end>CAP:
        tl.atomic_or(overflow,1)
        return
    if start==end:
        return
    R=tl.load(ptrs+b*4).to(tl.pointer_type(tl.int32))
    M=tl.load(ptrs+b*4+1).to(tl.pointer_type(tl.int32))
    C=tl.load(ptrs+b*4+2).to(tl.pointer_type(tl.float32))
    row=tl.load(free+i%N)
    base=tl.load(R+4*row)
    a=tl.load(W+6*i)
    x=tl.load(W+6*i+1)
    y=tl.load(W+6*i+2)
    e=tl.load(W+6*i+3)
    z=tl.load(W+6*i+4)
    h=tl.load(W+6*i+5)
    for off in range(start,end,32):
        edge=off+tl.arange(0,32)
        valid=edge<end
        slot=base+(edge-start)
        col=tl.load(M+2*slot,valid,0)
        j=tl.load(remap+col,valid,-1)
        ok=valid & (j>=0) & (j!=i%N)
        target=b*N+tl.maximum(j,0)
        ref=tl.load(M+2*slot+1,ok,0)
        tl.store(cols+edge,target,valid)
        A=tl.load(W+6*target,ok,0.)
        X=tl.load(W+6*target+1,ok,0.)
        Y=tl.load(W+6*target+2,ok,0.)
        E=tl.load(W+6*target+3,ok,0.)
        Z=tl.load(W+6*target+4,ok,0.)
        H=tl.load(W+6*target+5,ok,0.)
        for r in tl.static_range(3):
            g=_read(C,ref,ok,0,r)
            f=_read(C,ref,ok,1,r)
            l=_read(C,ref,ok,2,r)
            if r==0:
                p0=a*g+x*f+y*l
                p1=x*g+e*f+z*l
                p2=y*g+z*f+h*l
            elif r==1:
                q0=a*g+x*f+y*l
                q1=x*g+e*f+z*l
                q2=y*g+z*f+h*l
            else:
                r0=a*g+x*f+y*l
                r1=x*g+e*f+z*l
                r2=y*g+z*f+h*l
        dst=weights+edge*9
        tl.store(dst,p0*A+q0*X+r0*Y,valid)
        tl.store(dst+1,p0*X+q0*E+r0*Z,valid)
        tl.store(dst+2,p0*Y+q0*Z+r0*H,valid)
        tl.store(dst+3,p1*A+q1*X+r1*Y,valid)
        tl.store(dst+4,p1*X+q1*E+r1*Z,valid)
        tl.store(dst+5,p1*Y+q1*Z+r1*H,valid)
        tl.store(dst+6,p2*A+q2*X+r2*Y,valid)
        tl.store(dst+7,p2*X+q2*E+r2*Z,valid)
        tl.store(dst+8,p2*Y+q2*Z+r2*H,valid)


@triton.jit
def _message(x,offsets,cols,W,out,cap,WIDTH:tl.constexpr):
    i=tl.program_id(0)
    start=tl.load(offsets+i)
    end=tl.minimum(tl.load(offsets+i+1),cap)
    lane=tl.arange(0,WIDTH//3)
    a=tl.full((8,WIDTH//3),0.,tl.float32)
    b=tl.full((8,WIDTH//3),0.,tl.float32)
    c=tl.full((8,WIDTH//3),0.,tl.float32)
    for base in range(start,end,8):
        edge=base+tl.arange(0,8)
        ok=edge<end
        j=tl.load(cols+edge,ok,0)
        src=x+j[:,None]*WIDTH+3*lane[None,:]
        u=tl.load(src,ok[:,None],0.).to(tl.float32)
        v=tl.load(src+1,ok[:,None],0.).to(tl.float32)
        w=tl.load(src+2,ok[:,None],0.).to(tl.float32)
        k=W+edge*9
        a+=u*tl.load(k,ok,0.)[:,None]+v*tl.load(k+1,ok,0.)[:,None]+w*tl.load(k+2,ok,0.)[:,None]
        b+=u*tl.load(k+3,ok,0.)[:,None]+v*tl.load(k+4,ok,0.)[:,None]+w*tl.load(k+5,ok,0.)[:,None]
        c+=u*tl.load(k+6,ok,0.)[:,None]+v*tl.load(k+7,ok,0.)[:,None]+w*tl.load(k+8,ok,0.)[:,None]
    dst=out+i*WIDTH+lane*3
    tl.store(dst,tl.sum(a,0))
    tl.store(dst+1,tl.sum(b,0))
    tl.store(dst+2,tl.sum(c,0))


def message(x,offsets,cols,W):
    assert x.shape[1] in (24,96)
    x=x.contiguous()
    out=torch.empty_like(x)
    _message[(x.shape[0],)](x,offsets,cols,W,out,cols.numel(),x.shape[1],num_warps=2)
    return out


class _Symmetric(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,offsets,cols,W):
        ctx.save_for_backward(offsets,cols,W)
        return message(x,offsets,cols,W)

    @staticmethod
    @once_differentiable
    def backward(ctx,dy):
        return message(dy,*ctx.saved_tensors),None,None,None


class HessianGraph:
    """Single in-flight correction. Snapshot before FB overwrites native storage."""
    def __init__(self,views,n,free_idx,workspace):
        assert all(m.shape[1]==2 and inv.shape[1]==6 for _,m,_,inv in views)
        self.views=views
        self.ptrs=torch.tensor([[x.data_ptr() for x in row] for row in views],device='cuda',dtype=torch.int64)
        self.free=torch.arange(n,device='cuda',dtype=torch.int32) if free_idx is None else free_idx.int()
        self.remap=torch.full((n,),-1,device='cuda',dtype=torch.int32)
        self.N=self.free.numel()
        self.remap[self.free.long()]=torch.arange(self.N,device='cuda',dtype=torch.int32)
        self.rows=self.N*len(views)
        self.counts=torch.zeros(self.rows+1,device='cuda',dtype=torch.int32)
        self.offsets=torch.empty_like(self.counts)
        self.whiten=torch.empty((self.rows,6),device='cuda')
        self.overflow=torch.zeros(1,device='cuda',dtype=torch.int32)
        if not workspace:
            cap=max(1<<23,64*self.rows)
            workspace.extend([torch.empty(cap,device='cuda',dtype=torch.int32),torch.empty((cap,9),device='cuda')])
        self.cols,self.W=workspace

    @torch.no_grad()
    def snapshot(self,active):
        _whiten[(triton.cdiv(self.N,128),len(self.views))](self.ptrs,active,self.free,self.whiten,self.counts,self.N,128)
        torch.cumsum(self.counts,0,dtype=torch.int32,out=self.offsets)
        _pack[(self.rows,)](self.ptrs,self.free,self.remap,self.whiten,self.offsets,self.cols,self.W,self.overflow,self.N,self.cols.numel(),num_warps=1)

    def neighbor_mean(self,x):
        return _Symmetric.apply(x,self.offsets,self.cols,self.W)

    def check(self):
        if self.overflow.item():
            raise RuntimeError(f'BSR snapshot overflow rows={self.rows} blocks={self.offsets[-1].item()} maxdegree={self.counts.max().item()}')
