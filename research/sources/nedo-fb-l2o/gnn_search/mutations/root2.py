"""Triangular mixture with a shared Euclidean length; avoids a kink at equal norms."""
import numpy as np

def fuse(x,h):
    a=(x*x).sum(-1,keepdims=True)
    t=a+(h*h).sum(-1,keepdims=True)
    return h*np.sqrt(a/np.where(t>0,t,1.))
