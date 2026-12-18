"""A dimensionless current-to-history gate with no hard threshold."""
import numpy as np
def fuse(x,h):
    a=np.linalg.norm(x,axis=-1,keepdims=True)
    b=np.linalg.norm(h,axis=-1,keepdims=True)
    den=a+b
    return h*(a/np.where(den>0,den,1.))**2
