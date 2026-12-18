"""Child of the smooth rational response. Increase the influence of equal-size history
without allowing the gate derivative w.r.t. the current signal to exceed one."""
import numpy as np
def fuse(x,h):
    m=np.maximum(np.max(np.abs(x),-1,keepdims=True),np.max(np.abs(h),-1,keepdims=True))
    m=np.where(m>0,m,1.)
    a=2*((x/m)**2).sum(-1,keepdims=True)
    den=a+((h/m)**2).sum(-1,keepdims=True)
    return h*(a/np.where(den>0,den,1.))
