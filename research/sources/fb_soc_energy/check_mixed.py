# Independent float64 reference for the entire incremental contact VJP.
from fb import *
from enjade.common.fields import Field
def verify_mesh(op,grad):
    assert not op.p
    status,rows,keys,state,data,c,P=op.inputs
    ix=rows[0,:status[0,1].item()].long()
    ix=ix[ix>=0];ix=ix[c[0,ix]>0]
    if not ix.numel():return
    old=op.old[ix];packet=P[0,ix]
    n=state[0,ix,4:7].double()
    n=n/n.norm(dim=1,keepdim=True)
    dat=data[0].T[ix].double()
    mu=dat[:,12]
    assert (mu>0).all()
    co=c[0,ix].double()
    q=op.i[0,Field.fb_inverse].view(torch.float32).item()
    width=op.i[0,Field.mesh_width].view(torch.float32).item()
    same=(keys[0,:,ix]==op.keys[0,:,ix]).all(0)
    # Increment around the captured trial. Compare the bulk first variation
    # and contact terms, differentiating the cached local branch Jacobian.
    e=torch.zeros_like(op.x,dtype=torch.float64,requires_grad=True)
    def rel(pkt,z):
        ids=pkt[:,:4].contiguous().view(torch.int32).long()
        valid=(ids>=0)&(ids<len(z))
        return (z[ids.clamp(0,len(z)-1)]*torch.where(valid,pkt[:,4:8],0.).double()[:,:,None]).sum(1)
    y=rel(packet,op.x.double()+e)
    slip=y-dat[:,:3]
    dot=lambda u,v:(u*v).sum(-1)
    slip=slip-dot(n,slip)[:,None]*n
    K=old[:,8:17].double().reshape(-1,3,3).transpose(1,2)
    lam=state[0,ix,:3].double()-(torch.where(same[:,None,None],K,0.)@rel(torch.where(same[:,None],old,0.),e)[:,:,None]).squeeze(-1)
    L=dot(lam,n);T=lam-L[:,None]*n
    gap=dot(y,n)-dat[:,15]
    a=co.sqrt()[:,None]*torch.cat((L[:,None],T/mu[:,None]),1)
    b=torch.cat(((gap+(q*co*L).clamp_max(width)+mu*slip.norm(dim=1))[:,None],mu[:,None]*slip),1)/co.sqrt()[:,None]
    z=dot(a,a)+dot(b,b);h=2*(a[:,:1]*a[:,1:]+b[:,:1]*b[:,1:])
    u=h.norm(dim=1)
    root=((z+u).clamp_min(1.e-40).sqrt()+(z-u).clamp_min(1.e-40).sqrt())/2
    phi=torch.cat((root[:,None],h/(2*root[:,None])),1)-a-b
    fb=.5*phi.square().sum()
    work=-dot(lam,rel(packet,op.z.double()+e)).sum()
    val=fb+work+(e*op.free.r.double()).sum()
    g=torch.autograd.grad(val,e)[0][:op.n]
    diff=(g-grad.double()).norm()/g.norm()
    print('mixed VJP',len(ix),same.sum().item(),float(diff),float(work.detach()),float(fb.detach()),flush=True)
    assert diff<.002 and torch.isfinite(g).all()
