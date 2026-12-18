"""Bind the existing SMCG solver to Graph Mamba's frozen SOC operator."""
import torch
import subspace
from training.enjade_matrix import apply_cloth_matrix_views
from soc_action import add_contact_action

PENALTY=1.e-3
project=torch.compile(subspace.project,fullgraph=True,dynamic=True)
pullback=torch.compile(subspace.pullback,fullgraph=True,dynamic=True)

def propose(op,world,full):
    n=world.n
    previous=torch.zeros_like(full)
    previous[:,:n].copy_(world.history.dx)
    actions={}
    def action(owner):
        i=op.index[owner]
        enabled=(op.diag[owner]==0).all().int().reshape(1)
        def apply(d):
            ad=apply_cloth_matrix_views(op.views[owner],d,enabled)
            add_contact_action(op.contacts[owner],d,ad,enabled)
            return ad[:n]
        actions[owner]=(apply(full[i]),apply(previous[i]),enabled)
    world.stage(action)
    au,av,enabled=[torch.stack(xs) for xs in zip(*(actions[o] for o in world.owners))]
    rhs=world.packed_rhs[:,:n] if world.fast else torch.stack([v[:n] for v in world.rhs])
    step,q,r,a,b,op.cache=project(full[:,:n],previous[:,:n],au,av,rhs)
    for i,o in enumerate(world.owners):
        op.frozen[o]=(q[i,0,0],r[i],enabled[i])
    world.alpha=a.flatten().index_select(0,world.sel)
    world.beta=b.flatten().index_select(0,world.sel)
    valid=(enabled.flatten().bool() & (op.cache[-3].flatten()>0) &
           torch.isfinite(step).flatten(1).all(1) & torch.isfinite(q.flatten()))
    result=torch.zeros_like(full)
    result[:,:n]=torch.where(valid[:,None,None],step,0.)
    return result,valid.index_select(0,world.sel)

def vjp(op,world,g):
    ordered=torch.empty_like(g).index_copy_(0,world.sel,g)
    return pullback(op.cache,ordered,PENALTY).index_select(0,world.sel)
