"""Training-only Type II multisecant teacher. F is minus the native trial RHS."""
import torch

def dot(x,y):
    return (x*y).sum((1,2),keepdim=True)

def inverse_action(ss,ys,f):
    # Newest first. Modified Gram-Schmidt on Y, applying the identical
    # column operations to S. Retain only numerically independent pairs.
    Q=[]; U=[]
    count=torch.zeros_like(f[:,:1,:1])
    gamma=torch.ones_like(count)
    valid=torch.zeros_like(count,dtype=torch.bool)
    for s,y in zip(ss,ys):
        yy=dot(y,y)
        xx=dot(s,s)
        fresh=(yy>1e-30)&(xx>1e-30)&torch.isfinite(xx)&torch.isfinite(yy)
        gamma=torch.where(fresh&~valid,(xx/yy.clamp_min(1e-30)).sqrt(),gamma)
        valid=valid|fresh
        for q,u in zip(Q,U):
            coeff=dot(q,y)
            y=y-coeff*q
            s=s-coeff*u
        rem=dot(y,y)
        keep=fresh & (rem>1e-4*yy)
        scale=torch.where(keep,rem.clamp_min(1e-30).rsqrt(),0.)
        Q.append(y*scale); U.append(s*scale)
        count=count+keep.float()
    # B = gamma I + (S-gamma Y) Y^+, no n x n matrix.
    outside=f
    inside=torch.zeros_like(f)
    for q,u in zip(Q,U):
        a=dot(q,f)
        outside=outside-a*q
        inside=inside+a*u
    action=inside+gamma*outside
    covered=1-dot(outside,outside)/dot(f,f).clamp_min(1e-30)
    covered=torch.where(dot(f,f)>1e-30,covered.clamp(0.,1.),0.)
    return action,count,covered,gamma

class Teacher:
    def __init__(self,x):
        self.buffer=x.new_zeros((len(x),2,2,*x.shape[1:]))
    def reset(self,ids):
        self.buffer[ids]=0
    def step(self,sel,s,y,f,ok):
        prev=self.buffer.index_select(0,sel)
        pair=torch.stack((s,y),1)
        pairs=torch.cat((pair[:,None],prev),1)
        ss,ys=pairs.unbind(2)
        action,rank,cover,gamma=inverse_action(ss.unbind(1),ys.unbind(1),f)
        ok=ok & torch.isfinite(action).flatten(1).all(1) & torch.isfinite(pair).flatten(1).all(1)
        self.buffer.index_copy_(0,sel,torch.where(ok[:,None,None,None,None],pairs[:,:2],0.))
        action=torch.where(ok[:,None,None],action,0.)
        # At zero initialization there is no secant. Use F only as a
        # bootstrap VJP, never claim this is an observed displacement.
        loss=.5*dot(action,action).flatten()
        cos=dot(action,f)/(dot(action,action).sqrt()*dot(f,f).sqrt()).clamp_min(1e-30)
        metrics=torch.cat([rank,cover,gamma,cos,(rank==0).float()],1).squeeze(-1)
        return action,loss,torch.where(ok[:,None],metrics,0.).sum(0),ok
