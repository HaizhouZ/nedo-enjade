"""Feasibility with respect to frozen body planes and official DAT pairs."""
import torch
from dataclasses import replace

def separate(x,contact,margin):
    if contact is None:return x
    for k in range(contact.collision_normals.shape[1]):
        n=contact.collision_normals[:,k]
        point=contact.collision_points[:,k]
        depth=margin-((x-point)*n).sum(-1,keepdim=True)
        x=x+n*depth.clamp_min(0.)
    return x

def bound(x,y,contact):
    if contact is None:return y
    delta=y-x
    fraction=None
    for k in range(contact.collision_normals.shape[1]):
        n=contact.collision_normals[:,k]
        g=((x-contact.collision_points[:,k])*n).sum(-1,keepdim=True)
        closing=-(delta*n).sum(-1,keepdim=True)
        t=((.9*(g-1e-6).clamp_min(0.))/closing.clamp_min(1e-20)).clamp_max(1.)
        t=torch.where(closing>0,t,1.)
        fraction=t if fraction is None else torch.minimum(fraction,t)
    return x+delta*fraction

def initialize_group(group,contacts,target):
    # Official garment data has one body mesh. Exclude prescribed vertices
    # from its contact energy because their positions cannot be optimized.
    start=[]
    for i,e in enumerate(group):
        c=contacts[i]
        assert c.collision_normals.shape[1]==1
        if e.solver.has_pins:
            pinned=e.solver.model.pinned[:,None,None]
            points=torch.where(pinned,target[i,:,None,:]-0.1*c.collision_normals,c.collision_points)
            c=contacts[i]=replace(c,collision_points=points)
        start.append(separate(target[i],c,0.25*e.solver.model.config.body_contact_radius))
    return torch.stack(start)

def limit(group,sizes,candidate,proposal):
    # DAT and plane fractions are chosen outside the neural update graph.
    # The VJP treats these fractions as fixed and uses the actual trial.
    with torch.no_grad():
        steps=[]; gains=[]
        for e,x,y in zip(group,candidate.split(sizes),proposal.split(sizes)):
            y1=bound(x,y,e.state.body_contact)
            result=e.solver.dat.project(e.state.collision_snapshot,y1,x)
            z=result.positions
            move=y-x
            norm=move.square().sum(1,keepdim=True)
            gain=torch.where(norm>1e-18,((z-x)*move).sum(1,keepdim=True)/norm.clamp_min(1e-30),1.).clamp(0.,1.)
            gains.append(gain)
            steps.append(z)
        return torch.cat(steps),torch.cat(gains)
