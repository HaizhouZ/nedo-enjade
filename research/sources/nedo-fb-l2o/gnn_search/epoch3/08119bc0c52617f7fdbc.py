"""Parent: units/both/max/mean/material/direct

For u = |x|²/|h|², g = 1 - exp(-u) smoothly retains small history.
D_h(g h) has tangential eigenvalue g and radial eigenvalue
1 - (1 + 2u) exp(-u), in [1 - 2/sqrt(e), 1].  The norm of D_x is
2 sqrt(u) exp(-u) <= sqrt(2/e).  At h = 0 and x != 0 the exponential
extends flatly by zero.  At x = 0 the message is identically zero.
Both inputs are displacements. The gate is invariant under a global
translation, an orthogonal transformation and common positive scaling.
"""

import numpy as np


def fuse(x, h):
    a = np.hypot.reduce(x, axis=-1, keepdims=True)
    b = np.hypot.reduce(h, axis=-1, keepdims=True)
    # A ratio that overflows has a vanishing exponential. expm1 also
    # preserves the opposite regime, where the history is much larger.
    with np.errstate(over="ignore", under="ignore"):
        r = a / np.where(b == 0, 1.0, b)
        return h * np.where(b == 0, 1.0, -np.expm1(-(r * r)))


SPEC = {'aggregate': 'balanced_mean', 'context': 'material', 'encoding': 'balanced', 'history': 'both', 'readout': 'local2', 'swap': False, 'unit': 'review1'}
def route(A,q,b,h,s):
    k=q.sum(-1,keepdims=True)
    f=q/k
    x=b/np.sqrt(k)
    past=h/np.sqrt(k)
    step=s*np.sqrt(k)
    if SPEC['swap']: past,step=step,past
    deg=A.sum(axis=1,keepdims=True).clip(min=1)
    P=A/np.sqrt(deg*deg.T)
    if SPEC['aggregate']=='balanced_mean':P=A/np.maximum(deg,deg.T)
    z=(x+fuse(x,past))/2
    u=(x+fuse(x,step))/2
    # Dense reference only. A tensor implementation uses sparse propagation.
    def edge(signal,depth):
        source=f[:,:,None]*signal[:,None,:]
        t=source.reshape(len(x),9)
        v=P@t if depth==1 else P@(P@t)
        if depth==2 and SPEC['readout']=='cheb':v=2*v-t
        if depth==2 and SPEC['readout']=='diff':v=(t-v)/2
        if depth==2 and SPEC['readout']=='local2':
            return v.reshape(-1,3,3)
        return (f[:,:,None,None]*v.reshape(-1,1,3,3)).reshape(-1,9,3)
    return np.concatenate((f[:,:,None]*x[:,None,:],edge(z,1),edge(u,2)),1)

def policy(W,A,q,b,h,s):
    return (route(A,q,b,h,s)*W.ravel()[None,:,None]).sum(1)/np.sqrt(q.sum(-1,keepdims=True))
