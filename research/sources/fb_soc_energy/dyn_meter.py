import torch
def read_dynamics(state):
 op=next(iter(state.local.contacts.values()))
 n=state.n
 x=op.x[:n].view(5,-1,3).double()
 f=op.rhs[:n].view_as(x).double() # applied minus inertia, includes recovered forces
 bulk=op.free.r[:n].view_as(x).double()
 def moment(f):return (x[...,0]*f[...,1]-x[...,1]*f[...,0]).sum(1)
 u2=x[...,:2].square().sum((1,2))
 return torch.stack([moment(f),moment(bulk),u2,f.square().sum((1,2)),*f.sum(1).unbind(-1),*f.square().sum(1).unbind(-1),f.norm(dim=-1).amax(1),state.force()[0].view_as(x).double().square().sum((1,2))],1)
