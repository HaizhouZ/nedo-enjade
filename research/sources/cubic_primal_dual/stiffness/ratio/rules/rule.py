"""One-step, iteration-independent rule for an unpinned cloth. RHS = -gradient.
Use a fresh pair of zero history tensors per frame. The input is [N,3] in
world coordinates in the same units as enjade. P returns the one-hop mean.
"""
from pathlib import Path
import json
import torch

class ExplicitRule:
    def __init__(self, contact='fb', device='cuda'):
        if contact not in ('fb','prox'):
            raise ValueError('contact must be fb or prox')
        data=json.loads((Path(__file__).parent/'models'/f'{contact}_rule.json').read_text())
        self.w=torch.tensor(data['weight'][0],device=device)
        self.gain=torch.tensor(data['controller'],device=device)
        self.terms=data['terms']

    @torch.no_grad()
    def step(self,r,previous_r,previous_d,P):
        def rms(u,axes=(0,1)):
            return u.square().mean(axes,keepdim=True).clamp_min(1e-32).sqrt()
        def length(u):
            return u.square().sum(-1,keepdim=True).clamp_min(1e-32).sqrt()
        def corr(a,b):
            return (a*b).mean()/(rms(a)*rms(b))
        def sat(u,c=.3):
            return u/(length(u)+c)
        p,s=previous_r,previous_d
        g,d=rms(r),rms(s)
        x,y,z=r/g,p/g,s/d
        n=P(x)
        f={'rM':sat(x,.6),'rH':sat(x,2.5),'rV':sat(x,9.),
           'PrL':P(sat(x,.15)), 'Ps':P(z), 'PptH':P(torch.tanh(y/2.5)),
           'PrtH':P(torch.tanh(x/2.5)), 'PpM':P(sat(y,.6)),
           'rsdelta':sat(x-z,.5), 'prdelta':sat(y-x,.5),
           'rsaxis':torch.tanh(x)*torch.tanh(z).square(),
           'rsgate':sat(x)/(1+length(z)), 'rpgate':sat(x)/(1+length(y)),
           'psgate':sat(y)/(1+length(z)), 'rsdot':sat(z)*(sat(x)*sat(z)).sum(1,keepdim=True),
           'rA':x/rms(x,0), 'sA':z/rms(z,0), 'one':torch.ones_like(r),
           'rpatchL':x/(length(x)+length(n)+.15),
           'rsmoothL':n/(length(x)+length(n)+.15),'rsmoothH':n/(length(x)+length(n)+1.5),
           'rjointH':x/(length(x)+length(y)+length(z)+2.5)}
        v=sum(f[key]*self.w[:,i] for i,key in enumerate(self.terms))
        a=self.gain
        features=[g.log(),r.abs().mean()/g,r.abs().mean(0)/rms(r,0),rms(r,0).log()-g.log(),
                  corr(r,p),corr(r,s),corr(s,p),(g/rms(p)).log().clamp(-3,3),
                  (rms(s,0)/d).log().clamp(-2,2),s.abs().mean()/d]
        log_step=torch.where(d<1e-14,a[2],a[1]+a[0]*d.log()+sum(c*u for c,u in zip(a[3:].unbind(),features)))
        return v*log_step.exp()

class StagedRule:
    """Same API with an additional one-based iteration index, 1 through 200."""
    def __init__(self,contact='fb',device='cuda'):
        if contact not in ('fb','prox'):
            raise ValueError(contact)
        a=json.loads((Path(__file__).parent/'models'/f'{contact}_staged.json').read_text())
        self.keys=a['terms']
        self.weight=torch.tensor(a['weight'],device=device)
        self.phase=a['phase']
        self.scale=torch.tensor(a['scale'],device=device)
        self.ref=torch.tensor(a['ref'],device=device)
        self.beta=a['beta']
        self.mix=a.get('blend',0.)
        self.ctrl=torch.tensor(a['controller'],device=device) if self.mix else None

    @torch.no_grad()
    def step(self,r,previous_r,previous_d,P,iteration):
        from library import inputs,rms
        from clock import logscale
        if not 1<=iteration<=200:
            raise ValueError('iteration must be 1..200')
        j=iteration-1
        args=(r[None],previous_r[None],previous_d[None])
        cand=inputs(*args,lambda v:P(v[0])[None])
        w=self.weight[self.phase[j]]
        u=sum(cand[key][0]*w[:,i] for i,key in enumerate(self.keys))
        gain=self.scale[j]+self.beta*(rms(r[None]).log().reshape(())-self.ref[j])
        if self.mix:
            gain=(1-self.mix)*gain+self.mix*logscale(*args,self.ctrl)[0]
        return u*gain.exp()
