def live(op):
    status,rows,keys,hs,dat,c,p=op.inputs
    ix=rows.flatten()[:min(int(status[0,1]),op.cap)].long()
    ix=ix[(ix>=0)&(ix<op.cap)]
    ix=ix[c.flatten()[ix]>0]
    return ix
def snapshot(op):
    ix=live(op)
    return ix,op.inputs[3].reshape(-1,8)[ix,4:7].double()
def inspect(op,pre):
    ix=live(op)
    state=op.inputs[3].reshape(-1,8)[ix]
    f=state[:,:3].double()
    key=op.inputs[2].reshape(2,-1)[:,ix]
    keep=(key==op.keys.reshape(2,-1)[:,ix]).all(0)
    assert torch.equal(f,torch.where(keep[:,None],op.old[ix,17:20].double(),0.))
    mu=op.inputs[4].reshape(-1,op.cap)[12,ix][keep].double()
    lam=f[keep]
    n2=state[keep,4:7].double()
    oldid,n1=pre
    order=torch.argsort(oldid)
    pose=order[torch.searchsorted(oldid[order],ix[keep])]
    assert torch.equal(oldid[pose],ix[keep])
    n1=n1[pose]
    n1,n2=[torch.nn.functional.normalize(t,dim=-1) for t in (n1,n2)]
    def violation(n):
        L=(lam*n).sum(1)
        return (lam-L[:,None]*n).norm(dim=1)-mu*L
    old=violation(n1);new=violation(n2)
    loaded=lam.norm(dim=1)>1.e-4
    return dict(persist=len(lam),loaded=int(loaded.sum()),outside_old=int(((old>1.e-4)&loaded).sum()),outside_new=int(((new>1.e-4)&loaded).sum()),outside_001=int(((new>.01)&loaded).sum()),violation_peak=max(0.,float(new.max())) if len(new) else 0.,larger=int((new>old+1.e-4).sum()))
