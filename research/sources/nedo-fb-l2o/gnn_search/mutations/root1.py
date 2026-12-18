"""Keep the full signed history and smooth all nonzero pairs, including ties."""
import numpy as np

def fuse(x,h):
    a=(x*x).sum(-1,keepdims=True)
    t=a+(h*h).sum(-1,keepdims=True)
    return h*(a/np.where(t>0,t,1.))
