"""Parent: balanced/both/review1/symmetric/material/direct (70ad7a054aa8670b3184)

For r = |x|/|h|, round the origin with w = hypot(r, c) - c, c = 1/16.
Use g(r) = f(w), f(w) = tanh(w + w³/3). Then g ~ 8r² as r -> 0,
versus r² for review1. At h = 0, g extends flatly to 1 for x != 0.
Both arguments are displacements. The scalar gate is invariant under
orthogonal changes of frame and common scaling, and fusing is odd in h.

f is increasing and concave on w >= 0, since the sign of f'' is that
of w - (1+w²)² f and f >= tanh(w) >= w/sqrt(1+w²). Thus 0 <= g' <= 1
and r g' = (w + cw/(w+c)) f' <= f + c. The history derivative has
eigenvalues g and g - r g' in [-c, 1]. The current derivative norm is g'.
"""

import numpy as np


def fuse(x, h):
    a = np.hypot.reduce(x, axis=-1, keepdims=True)
    b = np.hypot.reduce(h, axis=-1, keepdims=True)
    # Rationalize the difference of nearly equal lengths for small x.
    den = np.hypot(a, b / 16) + b / 16
    with np.errstate(over="ignore", under="ignore"):
        w = (a / np.where(den > 0, den, 1.0)) * (a / np.where(b > 0, b, 1.0))
        return h * np.where(b > 0, np.tanh(w + w * w * w / 3), 1.0)


SPEC = {'aggregate': 'balanced_mean', 'context': 'material', 'encoding': 'balanced', 'history': 'both', 'readout': 'local2', 'swap': False, 'unit': 'review3'}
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
