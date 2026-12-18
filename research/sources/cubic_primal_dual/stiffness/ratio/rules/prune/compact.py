"""Closed explicit update, no iteration number, no teacher at inference.
The trained units are metres, newtons, and seconds, with z vertical.
"""
from pathlib import Path
import json
import torch

class CompactRule:
    def __init__(self, contact="fb", device="cuda", *, calibrate_first=False):
        if contact not in ("fb","prox"):
            raise ValueError(contact)
        spec=json.loads(Path(__file__).with_name(contact+"_compact.json").read_text())
        self.fb=contact=="fb"
        self.W=torch.tensor(spec['weights'],device=device)
        self.a=torch.tensor(spec['controller'],device=device)
        if calibrate_first:
            self.a[2]=torch.tensor(spec['cold_calibrated'],device=device)

    @torch.no_grad()
    def step(self,r,previous_r,previous_d,mean):
        """[N,3] floating point values. r is the enjade pre-solve RHS.
        Use zeros for both histories at a new frame. mean(v) returns the
        one-hop mesh-neighbor average of v, excluding the vertex itself.
        """
        def mag(v,axes=(0,1)):
            return v.square().mean(axes,keepdim=True).clamp_min(1.e-32).sqrt()
        def length(v):
            return v.square().sum(-1,keepdim=True).clamp_min(1.e-32).sqrt()
        def sat(v,c):
            return v/(length(v)+c)
        def cosine(v,u):
            return (v*u).mean()/(mag(v)*mag(u))
        p,s=previous_r,previous_d
        g,d=mag(r),mag(s)
        x,y,z=r/g,p/g,s/d
        common=[sat(x,.6 if self.fb else 2.5),sat(x-z,.5),mean(sat(x,.15)),
                torch.tanh(x)*torch.tanh(z).square()]
        rg=sat(x,.3)/(1+length(z))
        pg=sat(x,.3)/(1+length(y))
        if self.fb:
            n=mean(x)
            terms=common+[mean(z),x/(length(x)+length(n)+.15),rg,pg,
                          x/mag(x,0),torch.ones_like(x),
                          n/(length(x)+length(n)+.15),sat(y-x,.5)]
        else:
            terms=common+[pg,rg,mean(z),mean(torch.tanh(y/2.5)),
                          x/(length(x)+length(y)+length(z)+2.5),sat(x,9.)]
        v=sum(w*u for w,u in zip(self.W.unbind(),terms))
        a=self.a
        gain=(a[1]+a[0]*d.log()+a[3]*g.log()+a[4]*(r.abs().mean()/g)
              +a[6]*(mag(r,0).log()-g.log())+a[7]*cosine(r,p)+a[8]*cosine(r,s))
        return v*torch.where(d<1e-14,a[2],gain).exp()
