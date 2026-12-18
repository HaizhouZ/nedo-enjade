"""Fixed material sparsity for the native cloth tangent. SOC action remains dynamic."""
import torch
def layout(o,views):
    a=o.assembly
    d=a.data
    assert d.tasks and not d.bodies and not o.contact.area_enabled
    x,y=torch.from_dlpack(a.material.pairs).unbind(1)
    diag=x==y
    k=torch.arange(d.tasks,dtype=x.dtype,device=x.device)
    off=k[~diag].long()
    assert len(off)+d.soft==len(x)
    i,j=x[off],y[off]
    assert bool(((j>i)&(i>=0)&(j<d.soft)).all())
    r=torch.cat((i,j))
    c=torch.cat((j,i))
    refs=torch.cat((k[off]*36,k[off]*36+1))
    r,order=r.sort(stable=True)
    # Lower entries come before upper entries within each row.
    order=(torch.cat((i,j)).long()*d.soft+c).argsort()
    meta=torch.stack((c[order],refs[order]),1)
    rows=torch.zeros((d.soft,4),device=x.device,dtype=x.dtype)
    edges=torch.searchsorted(r,torch.arange(d.soft+1,dtype=x.dtype,device=x.device),out_int32=True)
    rows[:,0]=edges[:-1];rows[:,1]=edges[1:]
    dest=torch.from_dlpack(d.destinations)
    for axis in range(3):
        dest[axis].copy_(torch.where(diag,-3*x-1-axis,9*k+axis*3))
    dest[3].scatter_(0,torch.where(diag,x,d.tasks-k+x).long(),k)
    return (rows.flatten(),meta,*views[2:])
def refresh(o,contact):
    a=o.assembly
    o.pcg.initialize()
    # No enjade contact blocks in the cloth tangent. Do not touch SOC slots.
    ends=torch.from_dlpack(a.data.contact_ends)
    ends.copy_(torch.from_dlpack(a.local.contact_offsets)[:,:ends.shape[1]])
    if contact.p:
        active=contact.plane[1]
        old=active.clone()
        active.zero_()
    a.call_material()
    if contact.p:active.copy_(old)
