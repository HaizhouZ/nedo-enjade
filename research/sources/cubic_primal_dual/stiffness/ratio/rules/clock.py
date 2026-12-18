from library import *
def signals(r,p,s):
 g=rms(r);prev=rms(p);d=rms(s);ra=rms(r,1)
 m=r.abs().mean((1,2),keepdim=True)/g
 def corr(a,b):return (a*b).mean((1,2),keepdim=True)/(rms(a)*rms(b))
 cold=(d<1e-14)
 def prevstat(x):return torch.where(cold,0.,x)
 feats=[g.log(),m,r.abs().mean(1,keepdim=True)/ra,ra.log()-g.log(),prevstat(corr(r,p)),prevstat(corr(r,s)),prevstat(corr(s,p)),prevstat((g/prev).log().clamp(-3,3)),prevstat((rms(s,1)/d).log().clamp(-2,2)),s.abs().mean((1,2),keepdim=True)/d]
 return torch.cat([u.expand_as(ra) for u in feats],1)
def logscale(r,p,s,par):
 beta=par[0]
 z=signals(r,p,s)
 warm=par[1]+(z*par[3:]).sum(1)+beta*rms(s).reshape(-1,1).log()
 return torch.where(rms(s).reshape(-1,1)<1e-14,par[2],warm)
