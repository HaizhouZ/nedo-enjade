"""Topology-only, two-level residual for the 96-channel NeDO mean graph."""
from functools import lru_cache
import numpy as np
import torch
import triton
import triton.language as tl


@lru_cache(maxsize=64)
def hierarchy(n, edge_bytes):
    import scipy.sparse as sp
    edges = np.frombuffer(edge_bytes, dtype=np.int32).reshape(-1, 2)
    a = sp.csr_matrix((np.ones(len(edges)), edges.T), shape=(n,n))
    a = a.maximum(a.T)
    a.setdiag(1)
    # Greedy distance-2 independent set, then nearest-seed assignment.
    balls = (a @ a).tocsr()
    blocked = np.zeros(n, dtype=bool)
    seeds = []
    for i in range(n):
        if not blocked[i]:
            seeds.append(i)
            blocked[balls.indices[balls.indptr[i]:balls.indptr[i+1]]] = True
    m = len(seeds)
    labels = np.full(n, -1, dtype=np.int32)
    labels[seeds] = np.arange(m)
    for _ in range(2):
        nearest = np.full(n,m,dtype=np.int32)
        np.minimum.at(nearest,edges[:,0],np.where(labels[edges[:,1]]<0,m,labels[edges[:,1]]))
        take = (labels<0)&(nearest<m)
        labels[take] = nearest[take]
    assert (labels>=0).all()
    def norm(x):
        return (sp.diags(1/np.asarray(x.sum(1)).ravel()) @ x).tocsr()
    hard = sp.csr_matrix((np.ones(n),(np.arange(n),labels)),shape=(n,m))
    coarse = hard.T @ a @ hard
    coarse.data.fill(1)
    # Smooth interpolation at cluster boundaries. Both transfers preserve constants.
    P = norm(a) @ hard
    R = norm(P.T)
    return (norm(coarse) @ R).tocsr(), P.tocsr()


@triton.jit
def _spmm(x, ptr, col, w, out, src, dst, TILE:tl.constexpr):
    i=tl.program_id(0)
    b=tl.program_id(1)
    lo=tl.load(ptr+i)
    hi=tl.load(ptr+i+1)
    c=tl.arange(0,128)
    acc=tl.full((TILE,128),0.,tl.float32)
    for t in range(lo,hi,TILE):
        e=t+tl.arange(0,TILE)
        j=tl.load(col+e,e<hi,0)
        vals=tl.load(x+(b*src+j[:,None])*96+c[None,:],(e[:,None]<hi)&(c[None,:]<96),0.)
        acc+=vals.to(tl.float32)*tl.load(w+e,e<hi,0.)[:,None]
    tl.store(out+(b*dst+i)*96+c,tl.sum(acc,0),c<96)


def multiply(x,ptr,col,w,src):
    x=x.contiguous()
    dst=ptr.numel()-1
    batch=x.shape[0]//src
    assert x.shape[1]==96 and batch*src==x.shape[0]
    out=x.new_empty((batch*dst,96))
    _spmm[(dst,batch)](x,ptr,col,w,out,src,dst,8,num_warps=4)
    return out


class _Transfer(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,p,c,w,tp,tc,tw):
        ctx.save_for_backward(tp,tc,tw,p)
        return multiply(x,p,c,w,tp.numel()-1)

    @staticmethod
    def backward(ctx,dy):
        tp,tc,tw,p=ctx.saved_tensors
        return multiply(dy,tp,tc,tw,p.numel()-1),None,None,None,None,None,None


def buffers(a,device):
    def csr(x):
        x=x.tocsr()
        return tuple(torch.as_tensor(t,device=device) for t in
                     (x.indptr.astype(np.int32),x.indices.astype(np.int32),x.data.astype(np.float32)))
    return (*csr(a),*csr(a.T))


class CoarseGraph:
    def __init__(self,mesh,edges,n,projection):
        self.mesh=mesh
        self.projection=projection
        r,p=hierarchy(n,edges.int().cpu().numpy().tobytes())
        self.restrict=buffers(r,edges.device)
        self.prolong=buffers(p,edges.device)

    def neighbor_mean(self,x):
        fine=self.mesh.neighbor_mean(x)
        coarse=self.projection(_Transfer.apply(x,*self.restrict))
        return fine+_Transfer.apply(coarse,*self.prolong).to(fine.dtype)


def attach(model):
    with torch.random.fork_rng(devices=[]):
        layer=torch.nn.Linear(96,96,bias=False)
    torch.nn.init.zeros_(layer.weight)
    model.coarse=layer.to(next(model.parameters()).device)
