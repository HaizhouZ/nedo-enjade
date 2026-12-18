"""Child of the smooth rational response. Increase the influence of equal-size history
without allowing the gate derivative w.r.t. the current signal to exceed one."""
import numpy as np
def fuse(x,h):
    m=np.maximum(np.max(np.abs(x),-1,keepdims=True),np.max(np.abs(h),-1,keepdims=True))
    m=np.where(m>0,m,1.)
    a=2*((x/m)**2).sum(-1,keepdims=True)
    den=a+((h/m)**2).sum(-1,keepdims=True)
    return h*(a/np.where(den>0,den,1.))


SPEC = {'aggregate': 'balanced_mean', 'context': 'material', 'encoding': 'balanced', 'history': 'both', 'readout': 'local2', 'swap': False, 'unit': 'root3'}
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
