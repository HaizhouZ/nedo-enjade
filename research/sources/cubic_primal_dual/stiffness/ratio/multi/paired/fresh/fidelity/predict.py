"""Standalone 1-hop fitted operator. Uses no NeDO weights or simulator at inference.
Inputs are batches [B,V,3] with no pinned nodes. Edges are a bidirectional
single-graph CSR, unbatched. The caller applies the step, then stores the
actual accepted displacement, previous RHS, and returned log scale.
"""
import math
import torch
from torch.nn import functional as F

def initialize(rhs):
    return torch.zeros_like(rhs), torch.zeros_like(rhs), rhs.new_full((len(rhs),1,3),math.log(1e-4))

def load(filename,device='cuda'):
    return torch.load(filename,map_location=device,weights_only=True)

def predict(coef,neighbors,row_ptr,rhs,previous_rhs,previous_step,log_scale):
    def linear(x,key):
        a=coef[key]
        return torch.addmm(a[-1],x,a[:-1])
    def normalize(x):
        return x*torch.rsqrt(x.square().sum(-1,keepdim=True)/96+1.e-5)
    b,n=rhs.shape[:2]
    g=rhs.square().mean((-2,-1),keepdim=True).clamp_min(1e-30).sqrt()
    f=torch.cat([-rhs/g,-previous_rhs/g,previous_step/log_scale.exp()],-1)
    x=10*torch.tanh(.1*f.flatten(0,1))
    e=linear(F.silu(linear(x,'inp')),'enc')
    msg=linear(normalize(e),'msg').view(b,n,-1)
    pooled=F.embedding_bag(neighbors,msg.transpose(0,1).reshape(n,-1),row_ptr,mode='mean',include_last_offset=True)
    y=e+pooled.reshape(n,b,-1).transpose(0,1).flatten(0,1)
    a=F.gelu(linear(normalize(y),'mix'))
    v=normalize(linear(torch.cat([y,a],1),'out'))
    d=linear(torch.cat([v,F.silu(linear(v,'tip'))],1),'head').tanh().view(b,n,3)
    u=linear(F.silu(linear(v.view(b,n,-1).mean(1),'sa')),'sb')
    new_log=(log_scale+2*torch.tanh(u[:,None]*.5)-1).clamp_min(-20.)
    return d*new_log.exp(),new_log
