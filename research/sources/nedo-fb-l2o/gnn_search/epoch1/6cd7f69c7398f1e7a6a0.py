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

SPEC = {'aggregate': 'balanced_mean', 'context': 'constant', 'encoding': 'balanced', 'history': 'force', 'readout': 'direct', 'unit': 'review1'}

def channels(A,q,b,h,s):
    k=q.sum(-1,keepdims=True)
    f=q/k
    if SPEC['context']=='squared':f=f*f
    if SPEC['context']=='constant':f=np.ones_like(k)
    scale=np.sqrt(k) if SPEC['encoding']=='balanced' else k
    x=b/scale
    past=h/scale
    prev=s*(k/scale)
    v=[x]
    if SPEC['history'] in ('force','both'):v.append(fuse(x,past))
    if SPEC['history'] in ('step','both'):v.append(fuse(x,prev))
    V=np.stack(v,axis=1)
    deg=A.sum(axis=1,keepdims=True).clip(min=1)
    mode=SPEC['aggregate']
    if mode=='mean':P=A/deg
    if mode=='symmetric':P=A/np.sqrt(deg*deg.T)
    if mode=='global':P=np.ones_like(A)/len(A)
    if mode=='balanced_mean':P=A/np.maximum(deg,deg.T)
    return V,f,P,scale/k

def policy(W,A,q,b,h,s):
    V,f,P,units=channels(A,q,b,h,s)
    mixing=(f@W.reshape(-1,f.shape[1]).T).reshape(len(A),2,-1)
    node=mixing@V
    return units*(node[:,0]+P@node[:,1])
