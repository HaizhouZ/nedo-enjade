"""One-hop 4-head attention on symmetric CSR. No self edge or cross-world mixing."""
import torch
import triton
import triton.language as tl

def prepare_edges(graph):
    p=graph.row_ptr
    n=p.numel()-1
    deg=p.diff()
    src=graph.neighbors.long()
    dst=torch.arange(n,device=p.device).repeat_interleave(deg,output_size=len(src))
    # The mapping works even when the order of the neighbors is not sorted.
    ids=dst*n+src
    normal=ids.argsort()
    transposed=(src*n+dst).argsort()
    reverse=torch.empty_like(normal)
    reverse[normal]=transposed
    if not torch.equal(ids[reverse],src*n+dst):
        raise ValueError('Mesh adjacency must be symmetric')
    object.__setattr__(graph,'reverse',reverse.int())
    object.__setattr__(graph,'tile',triton.next_power_of_2(max(8,int(deg.max()))))

@triton.jit
def _local(QK,V,R,P,A,O,T:tl.constexpr):
    ih=tl.program_id(0)
    i=ih//4
    h=ih%4
    e=tl.load(P+i)+tl.arange(0,T)
    valid=e<tl.load(P+i+1)
    j=tl.load(R+e,valid,0)
    d=tl.arange(0,4)
    c=tl.arange(0,32)
    q=tl.load(QK+i*32+h*4+d)
    k=tl.load(QK+j[:,None]*32+16+h*4+d[None,:])
    s=tl.sum(q[None,:]*k,1)*0.5
    s=tl.where(valid,s,-float('inf'))
    w=tl.where(valid,tl.exp(s-tl.max(s,0)),0.)
    a=w/tl.maximum(tl.sum(w,0),1.)
    tl.store(A+e*4+h,a,valid)
    v=tl.load(V+j[:,None]*96+h*24+c[None,:],valid[:,None]&(c[None,:]<24),0.)
    tl.store(O+ih*24+c,tl.sum(a[:,None]*v,0),c<24)

@triton.jit
def _query(QK,V,R,P,A,O,DO,DQK,DS,T:tl.constexpr):
    ih=tl.program_id(0)
    i=ih//4
    h=ih%4
    e=tl.load(P+i)+tl.arange(0,T)
    valid=e<tl.load(P+i+1)
    j=tl.load(R+e,valid,0)
    d=tl.arange(0,4)
    c=tl.arange(0,32)
    a=tl.load(A+e*4+h,valid,0.)
    do=tl.load(DO+ih*24+c,c<24,0.)
    o=tl.load(O+ih*24+c,c<24,0.)
    v=tl.load(V+j[:,None]*96+h*24+c[None,:],valid[:,None]&(c[None,:]<24),0.)
    ds=0.5*a*tl.sum((v-o[None,:])*do[None,:],1)
    tl.store(DS+e*4+h,ds,valid)
    k=tl.load(QK+j[:,None]*32+16+h*4+d[None,:])
    tl.store(DQK+i*32+h*4+d,tl.sum(ds[:,None]*k,0))

@triton.jit
def _key_value(QK,R,P,REV,A,DO,DQK,DS,DV,T:tl.constexpr):
    ih=tl.program_id(0)
    i=ih//4
    h=ih%4
    e=tl.load(P+i)+tl.arange(0,T)
    valid=e<tl.load(P+i+1)
    j=tl.load(R+e,valid,0)
    t=tl.load(REV+e,valid,0)
    d=tl.arange(0,4)
    c=tl.arange(0,32)
    a=tl.load(A+t*4+h,valid,0.)
    ds=tl.load(DS+t*4+h,valid,0.)
    q=tl.load(QK+j[:,None]*32+h*4+d[None,:])
    do=tl.load(DO+j[:,None]*96+h*24+c[None,:],valid[:,None]&(c[None,:]<24),0.)
    tl.store(DQK+i*32+16+h*4+d,tl.sum(ds[:,None]*q,0))
    tl.store(DV+ih*24+c,tl.sum(a[:,None]*do,0),c<24)

class LocalAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx,qk,x,g):
        assert qk.is_contiguous() and x.is_contiguous() and x.shape==(len(qk),96)
        a=x.new_empty((len(g.neighbors),4))
        y=torch.empty_like(x)
        _local[(len(x)*4,)](qk,x,g.neighbors,g.row_ptr,a,y,g.tile,num_warps=1)
        ctx.save_for_backward(qk,x,a,y)
        ctx.graph=g
        return y
    @staticmethod
    def backward(ctx,dy):
        qk,x,a,y=ctx.saved_tensors
        g=ctx.graph
        ds=torch.empty_like(a)
        dqk=torch.empty_like(qk)
        dx=torch.empty_like(x)
        dy=dy.contiguous()
        grid=(len(x)*4,)
        _query[grid](qk,x,g.neighbors,g.row_ptr,a,y,dy,dqk,ds,g.tile,num_warps=1)
        _key_value[grid](qk,g.neighbors,g.row_ptr,g.reverse,a,dy,dqk,ds,dx,g.tile,num_warps=1)
        return dqk,dx,None
