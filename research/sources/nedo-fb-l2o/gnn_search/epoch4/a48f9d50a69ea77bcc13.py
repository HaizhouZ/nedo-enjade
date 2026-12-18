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



SPEC = {'aggregate': 'symmetric', 'context': 'material', 'encoding': 'balanced', 'history': 'both', 'power': 0.25, 'readout': 'local2', 'share': 'diagonal_plus_cross', 'swap': False, 'unit': 'review2'}
def route(A,q,b,h,s):
    k=q.sum(-1,keepdims=True)
    f=(q/k)**SPEC["power"]
    f=f/f.sum(-1,keepdims=True)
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
        B=f[:,:,None,None]*v.reshape(-1,1,3,3)
        share=SPEC['share']
        if share=='source': return B.sum(1)
        if share=='receiver': return B.sum(2)
        if share=='full': return B.reshape(-1,9,3)
        diag=[B[:,i,i] for i in range(3)]
        other=[B[:,i,j]+B[:,j,i] for i in range(3) for j in range(i)]
        return np.stack(diag+(other if share=='symmetric' else [sum(other)]),1)
    return np.concatenate((f[:,:,None]*x[:,None,:],edge(z,1),edge(u,2)),1)

def policy(W,A,q,b,h,s):
    return (route(A,q,b,h,s)*W.ravel()[None,:,None]).sum(1)/np.sqrt(q.sum(-1,keepdims=True))
