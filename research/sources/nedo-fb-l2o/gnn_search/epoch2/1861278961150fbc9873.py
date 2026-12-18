"""Child of the smooth rational response. Increase the influence of equal-size history
without allowing the gate derivative w.r.t. the current signal to exceed one."""
import numpy as np
def fuse(x,h):
    m=np.maximum(np.max(np.abs(x),-1,keepdims=True),np.max(np.abs(h),-1,keepdims=True))
    m=np.where(m>0,m,1.)
    a=2*((x/m)**2).sum(-1,keepdims=True)
    den=a+((h/m)**2).sum(-1,keepdims=True)
    return h*(a/np.where(den>0,den,1.))

SPEC = {'aggregate': 'balanced_mean', 'context': 'material', 'encoding': 'balanced', 'history': 'force', 'readout': 'direct', 'unit': 'root3'}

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
