"""Square of the current response saturates later. Stress test a sharper crossover."""
import numpy as np
def fuse(x,h):
    a=4*(x*x).sum(-1,keepdims=True)
    d=a+(h*h).sum(-1,keepdims=True)
    return h*(a/np.where(d>0,d,1.))
