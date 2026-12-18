import numpy as np
def fuse(x,h):
    a=np.linalg.norm(x,axis=-1,keepdims=True)
    t=np.maximum(a,np.linalg.norm(h,axis=-1,keepdims=True))
    return h*(a/np.where(t>0,t,1.))
