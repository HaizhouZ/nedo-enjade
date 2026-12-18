"""CPU reference, [B,N,3] physical vectors, a shared symmetric graph for each batch.
Each hidden layer learns two mixed 3-vectors per channel. Coordinates are not features.
"""
import math
from dataclasses import dataclass,asdict
import torch
from torch import nn

@dataclass(frozen=True)
class Spec:
    width: int=96
    depth: int=3
    expand: int=2
    # mix or the concatenated sum and difference, and an optional local layer
    graph: str="mix"
    nonlin: str="project"
    edge: bool=False
    head: str="bounded"
    skip: bool=True
    stem: str="signed"

def propagate(P,x):
    b,n=x.shape[:2]
    t=x.transpose(0,1).reshape(n,-1)
    v=P@t if P.layout==torch.strided else torch.sparse.mm(P,t)
    return v.reshape(n,b,*x.shape[2:]).transpose(0,1)

def pair(a,b,kind):
    # One shared numerical change of coordinates, cancels algebraically.
    m=torch.maximum(a.abs().amax(-1,True),b.abs().amax(-1,True))
    m=torch.where(m>0,m,1.).detach()
    u,v=a/m,b/m
    A=(u*u).sum(-1,True)
    H=(v*v).sum(-1,True)
    S=(u*v).sum(-1,True)
    D=torch.where(A+H>0,A+H,1.)
    if kind=='project': y=2.5*(A*v-0.5*S*u)/D
    elif kind=='dot': y=3.*(S*u)/D
    elif kind=='gate': y=2.*(A*v)/D
    elif kind=='plus': y=0.8*(u+2.*(A*v-0.5*S*u)/D)
    elif kind=='swapgate': y=2.*(H*u)/D
    elif kind=='reflect': y=(2*S*u+(H-A)*v)/D
    else: raise ValueError(kind)
    return m*y

def bounded(x,z,P,layers=1):
    # Radius is shared only within each one-ring, no pooling across examples.
    # On non-isolated nodes sum R_i² equals sum |x_i|².
    one=torch.ones_like(x[...,:1])
    # Column normalization of the symmetric weights.
    col=propagate(P,one)
    nz=col>0.
    r=torch.linalg.vector_norm(x,dim=-1,keepdim=True)
    R2=r.square()
    for _ in range(layers):
        incoming=propagate(P,R2/torch.where(nz,col,1.))
        R2=torch.where(nz,.5*(R2+incoming),R2)
    R=torch.sqrt(torch.where(R2>0,R2,1.))
    denom=torch.linalg.vector_norm(torch.cat((R,z),-1),dim=-1,keepdim=True)
    return torch.where(R2>0,z*(R/denom),0.)

class WideGNN(nn.Module):
    """Paired row norms constrain effective weights, NOT a scale factor hidden
    in unconstrained trainable weights. Inference has no weight projection."""
    def __init__(self,spec=Spec()):
        super().__init__()
        self.spec=spec
        self.matrices=nn.ParameterList()
        self.graphs=[]
        c=9+9*int(spec.edge)
        for depth in range(spec.depth):
            # First layer in each block mixes local and neighboring channels.
            self.graphs.append(spec.graph)
            self.matrices.append(nn.Parameter(torch.empty(2*spec.width,2*c)))
            c=spec.width
            if spec.expand>1:
                self.graphs.extend(['local','local'])
                self.matrices.append(nn.Parameter(torch.empty(2*c*spec.expand,c)))
                self.matrices.append(nn.Parameter(torch.empty(2*c,c*spec.expand)))
        self.readout=nn.Parameter(torch.empty(1,c))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self):
        for a in self.matrices: a.normal_()
        self.readout.normal_(0,1/math.sqrt(self.readout.shape[1]))
        self.retract_()

    @torch.no_grad()
    def retract_(self):
        for a in self.matrices:
            w=a.view(2,-1,a.size(-1))
            size=w.square().sum((0,2),keepdim=True).sqrt()
            w.div_(torch.where(size>0,size,1.))
            w[0,:,0].add_((size.flatten()==0).to(w.dtype))
        self.readout.div_(torch.maximum(self.readout.norm()/4,self.readout.new_ones(())))

    def initial_history(self,x):
        return x.new_zeros(*x.shape[:-1],6)

    @torch.no_grad()
    def commit(self,history,gradient,applied,accepted,pinned,reset=None):
        fresh=torch.cat((-gradient,applied),-1).masked_fill(pinned.reshape(-1,gradient.size(1),1),0)
        out=torch.where(accepted[:,None,None],fresh,history)
        return out if reset is None else out.masked_fill(reset[:,None,None],0.)

    def features(self,x,h,s,f,P):
        if self.spec.stem=='signed':
            v=[x,pair(x,h,'project'),pair(x,s,'project')]
        elif self.spec.stem=='relative':
            v=[x,pair(x,h,'gate'),pair(x,s,'gate')]
        elif self.spec.stem=='contrast':
            v=[x,pair(x,h-x,'project'),pair(x,s,'project')]
        else:raise ValueError(self.spec.stem)
        Z=torch.stack(v,2)
        if self.spec.edge:
            from edge import edge
            Z=torch.cat((Z,edge(x,h,s,P)),2)
        # Tensor product with local proportions retains directional information.
        return (f[...,None,None]*Z[:,:,None]).flatten(2,3)*math.sqrt(3.)

    def apply_net(self,inputs,weights,x,P,fixed):
        z=inputs
        for i,(g,w) in enumerate(zip(self.graphs,weights[:-1])):
            if g!='local':
                base=z
                p=propagate(P,z)
                if g=='mix': z=torch.cat((z,p),2)
                elif g=='contrast': z=torch.cat((z,pair(z,p,'project')),2)
                elif g=='modulate': z=torch.cat((z,p+pair(p,z,'project')),2)
                elif g=='before': z=torch.cat((z,propagate(P,pair(z,z.roll(1,2),'project'))),2)
                elif g=='split':z=torch.cat((z+p,z-p),2)/math.sqrt(2.)
                elif g=='high':z=torch.cat((z,z-p),2)
                elif g=='smooth':z=torch.cat((z,(z+p)*.5),2)
                else:raise ValueError(g)
            # [batch, out, in] across channel dimension only.
            t=(z.transpose(2,3).flatten(1,2)@w.mT).unflatten(1,(-1,3)).transpose(2,3)
            a,b=t.chunk(2,dim=2)
            z=pair(a,b,self.spec.nonlin)*math.sqrt(2.)
            if self.spec.skip and i>0 and g!='local':
                z=(z+base)/math.sqrt(2.)
            if self.spec.expand>1 and g!='local': mid=z
            if self.spec.skip and self.spec.expand>1 and i%3==2:
                z=(z+mid)/math.sqrt(2.)
            z=z.masked_fill(fixed[...,None],0.)
        raw=(z.transpose(2,3).flatten(1,2)@weights[-1].mT).reshape_as(x)
        if self.spec.head=='bounded':out=x+0.95*bounded(x,raw,P)
        elif self.spec.head=='spread':out=x+0.95*bounded(x,raw,P,self.spec.depth)
        elif self.spec.head=='slow':out=(x+0.95*bounded(x,raw,P,self.spec.depth))/4
        elif self.spec.head=='raw':out=raw
        elif self.spec.head=='light':out=0.25*x+raw
        elif self.spec.head=='direct':out=raw
        elif self.spec.head=='residual':out=x+raw
        else:raise ValueError(self.spec.head)
        return out.masked_fill(fixed,0.)

    def forward(self,*,gradient,q,history,P,pinned=None,trace=False,weights=None):
        n=gradient.shape[1]
        fixed=(torch.zeros_like(gradient[...,:1],dtype=torch.bool) if pinned is None else pinned.reshape(-1,n,1))
        k=q.sum(-1,True).masked_fill(fixed,1.)
        root=k.sqrt()
        x=-gradient.masked_fill(fixed,0.)/root
        h,s=history.detach().masked_fill(fixed,0.).chunk(2,-1)
        f=(q/k).masked_fill(fixed,0.)
        features=self.features(x,h/root,s*root,f,P)
        if weights is None:
            weights=tuple(a[None].expand(len(x),-1,-1) for a in [*self.matrices,self.readout])
        out=self.apply_net(features,weights,x,P,fixed)/root
        return (out,weights) if trace else out
