"""Two SMCG matrix actions in one launch over independent, equal-size worlds."""
import torch
import triton
import triton.language as tl

@triton.jit
def _dual(table,active,u,v,au,av,N:tl.constexpr,M:tl.constexpr,D:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(1)
    r=tl.program_id(0)*B+tl.arange(0,B)
    ok=r<N
    idx=i*N+r
    a=tl.full((B,),0.,tl.float32)
    b=tl.full((B,),0.,tl.float32)
    if tl.load(active+i)!=0:
        rows=tl.load(table+4*i).to(tl.pointer_type(tl.int32))
        meta=tl.load(table+4*i+1).to(tl.pointer_type(tl.int32))
        coef=tl.load(table+4*i+2).to(tl.pointer_type(tl.float32))
        inv=tl.load(table+4*i+3).to(tl.pointer_type(tl.float32))
        vertex=r//3
        ax=r%3
        slot=tl.load(rows+4*vertex,ok,0)
        end=tl.load(rows+4*vertex+1,ok,0)
        while tl.max((slot<end).to(tl.int32),0)>0:
            live=slot<end
            col=tl.load(meta+slot*M,live,0)
            ref=tl.load(meta+slot*M+1,live,0)
            for j in tl.static_range(3):
                lo=tl.minimum(ax,j)
                offset=tl.where((ref&2)!=0,lo*3-lo*(lo+1)//2+tl.maximum(ax,j),tl.where((ref&1)!=0,3*j+ax,3*ax+j))
                w=tl.load(coef+(ref>>2)+offset,live,0.)
                at=i*N+3*col+j
                a+=w*tl.load(u+at,live,0.)
                b+=w*tl.load(v+at,live,0.)
            slot+=1
        for j in tl.static_range(3):
            w=tl.load(inv+r*D+3+j,ok,0.)
            at=i*N+3*vertex+j
            a+=w*tl.load(u+at,ok,0.)
            b+=w*tl.load(v+at,ok,0.)
    tl.store(au+idx,a,ok)
    tl.store(av+idx,b,ok)

class Dual:
    def __init__(self,views):
        self.views=views
        self.m,self.d=views[0][1].shape[1],views[0][3].shape[1]
        assert all(tuple(t.dtype for t in vs)==(torch.int32,torch.int32,torch.float32,torch.float32) and all(t.is_contiguous() for t in vs) and (vs[1].shape[1],vs[3].shape[1])==(self.m,self.d) for vs in views)
        self.ptr=torch.tensor([[t.data_ptr() for t in vs] for vs in views],device=views[0][0].device,dtype=torch.int64)
    @torch.no_grad()
    def __call__(self,u,v,active):
        u,v=u.contiguous(),v.contiguous()
        assert u.shape==v.shape and u.shape[0]==len(self.views) and u.dtype==v.dtype==torch.float32
        au,av=torch.empty_like(u),torch.empty_like(v)
        n=u[0].numel()
        _dual[(triton.cdiv(n,32),len(self.views))](self.ptr,active,u,v,au,av,n,self.m,self.d,32,num_warps=1)
        return au,av
