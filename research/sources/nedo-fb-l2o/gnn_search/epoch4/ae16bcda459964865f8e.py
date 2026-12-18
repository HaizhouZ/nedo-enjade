"""Keep the full signed history and smooth all nonzero pairs, including ties."""
import numpy as np

def fuse(x,h):
    a=(x*x).sum(-1,keepdims=True)
    t=a+(h*h).sum(-1,keepdims=True)
    return h*(a/np.where(t>0,t,1.))



SPEC = {'aggregate': 'symmetric', 'context': 'material', 'encoding': 'balanced', 'history': 'both', 'power': 0.25, 'readout': 'local2', 'share': 'diagonal_plus_cross', 'swap': False, 'unit': 'root1'}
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
