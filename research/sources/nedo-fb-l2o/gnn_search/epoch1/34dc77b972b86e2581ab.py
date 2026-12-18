"""Parent: units/both/soft/mean/material/direct

Set a = |x|, b = |h|, q = a²/(a²+b²) and P = xxᵀ/a² for a > 0.
The odd map q (I - P/2) h retains both directions, favoring transverse
history. D_h(q h) has eigenvalues q and q(2q-1). Left multiplication
by I - P/2 is nonexpansive. In x the radial derivative has norm at
most 2ab³/(a²+b²)² <= 3 sqrt(3)/8. A unit transverse variation of P
has norm 1/a, giving ab/(2(a²+b²)) <= 1/4. By Cauchy-Schwarz the
combined bound is sqrt(31)/8. Expanding qP removes the pole at x=0.
Displacements, dot products and degree-one scaling ensure covariance.
"""

import numpy as np


def fuse(x, h):
    # Normalize both inputs together to keep the quadratic terms finite.
    scale = np.maximum(np.max(np.abs(x), axis=-1, keepdims=True),
                       np.max(np.abs(h), axis=-1, keepdims=True))
    scale = np.where(scale == 0, 1.0, scale)
    u, v = x / scale, h / scale
    xx = np.sum(u * u, axis=-1, keepdims=True)
    xh = np.sum(u * v, axis=-1, keepdims=True)
    s = xx + np.sum(v * v, axis=-1, keepdims=True)
    return scale * ((xx * v - 0.5 * xh * u) / np.where(s == 0, 1.0, s))

SPEC = {'aggregate': 'balanced_mean', 'context': 'material', 'encoding': 'balanced', 'history': 'force', 'readout': 'direct', 'unit': 'review2'}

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
