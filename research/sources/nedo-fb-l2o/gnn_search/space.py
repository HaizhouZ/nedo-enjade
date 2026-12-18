"""Training-free graph grammar. No optimizer, model checkpoint or solver dependencies."""
import itertools
import numpy as np
KEYS=('encoding','history','unit','aggregate','context','readout')
FIRST=dict(encoding=['rms','raw','units'],history=['cold','force','step','both'],
           unit=['add','ratio','max','soft'],aggregate=['mean','symmetric','sum','global'],
           context=['constant','material','affine','squared'],readout=['direct','factor','free','hidden'])
def configs():
    return [dict(zip(KEYS,x)) for x in itertools.product(*FIRST.values()) if x[1]!='cold' or x[2]=='add']
def signature(c):return '/'.join(c[k] for k in KEYS)
def mag(x):return np.sqrt((x*x).sum(-1,keepdims=True))
def div(x,y):return x/np.where(y!=0,y,1.)
def features(q,kind):
    t=q/q.sum(-1,keepdims=True)
    if kind=='material':return t
    if kind=='squared':return t*t
    if kind=='affine':return np.concatenate((t,np.ones_like(t[:,:1])),axis=1)
    if kind=='constant':return np.ones_like(t[:,:1])
    if kind=='hinge':return np.concatenate((t,np.maximum(2*t-1,0.)),axis=1)/2
    raise KeyError(kind)
def ns(c):return 1+{'cold':0,'step':1,'force':1,'both':2}[c['history']]
def wshape(c):return 2,ns(c),features(np.ones((1,3)),c['context']).shape[-1]
def parameters(c,rng):
    # Fixed probes from a declared parameter box. No fitting to a score.
    s=wshape(c); W=rng.uniform(-1.,1.,s)
    if c['readout']!='free':
        main=W[0,0].copy()
        W*=.125/(2*s[1]-1)
        W[0,0]=.375+main*.125
    return W
def structure(c,A,q,b,h,s):
    k=q.sum(-1,keepdims=True)
    if c['encoding']=='units':
        x=b/k
        prev=h/k
    elif c['encoding']=='raw':
        x=b
        prev=h
    else:
        x=div(b,np.sqrt((b*b).mean()))
        prev=div(h,np.sqrt((h*h).mean()))
    taps={'both':[prev,s],'cold':[],'step':[s],'force':[prev]}[c['history']]
    z=[x]
    for t in taps:
        a,v=mag(x),mag(t)
        if c['unit']=='add':y=t
        if c['unit']=='soft':y=t*div(a,a+v)
        if c['unit']=='max':y=t*div(a,np.maximum(a,v))
        if c['unit']=='ratio':y=div(t,v)*a
        if c['unit']=='euclid':y=t*div(a,np.hypot(a,v))
        z.append(y)
    z=np.stack(z,1)
    u=features(q,c['context'])
    d=A.sum(1,keepdims=True).clip(min=1)
    how=c['aggregate']
    if how=='mean':P=A/d
    if how=='symmetric':P=A/np.sqrt(d*d.T)
    if how=='sum':P=A
    if how=='global':P=np.ones_like(A)/len(A)
    if how=='lazy':P=(A/d+np.eye(len(A)))/2
    return u,z,P
def apply(c,W,A,q,b,h,s):
    u,z,P=structure(c,A,q,b,h,s)
    if c['readout']=='hidden':
        # Two positive-homogeneous layers. Different rows can exchange scale.
        u=np.maximum(u@np.eye(u.shape[1]),0.)
    mat=u@W.reshape(-1,W.shape[2]).T
    vals=mat.reshape(len(b),2,-1)@z
    return vals[:,0]+P@vals[:,1]
def proof_gates(c):
    failures=[]
    if c['encoding']!='units':failures.append('units')
    if c['encoding']=='rms':failures.append('absolute')
    if c['history']=='cold':failures.append('no_adaptation')
    if c['unit']=='add' and c['history']!='cold':failures.append('zero')
    if c['unit']=='ratio':failures.append('memory_discontinuity')
    if c['aggregate']=='sum':failures.append('degree')
    if c['readout']=='free':failures.append('current_kernel')
    if c['readout'] in ('factor','hidden'):failures.append('gauge')
    if c['context']=='affine':failures.append('feature_nullspace')
    return failures
