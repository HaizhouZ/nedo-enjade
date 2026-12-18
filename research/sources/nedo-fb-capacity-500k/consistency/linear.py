"""Read-only diagnostics for SOC mesh packets. Matrices act on local 3-vectors."""
import torch
def capture(op):
 status,rows,keys,hs,dat,c,p=op.inputs
 ix=rows.flatten()[:min(int(status[0,1]),op.cap)].long()
 ix=ix[(ix>=0)&(ix<op.cap)]
 ix=ix[c.flatten()[ix]>0]
 packet=p.view(-1,20)[ix]
 ids=packet[:,:4].contiguous().view(torch.int32).long()
 ok=(ids>=0)&(ids<op.n)
 weights=torch.where(ok,packet[:,4:8],0.).double()
 ids=torch.where(ok,ids,0)
 native=packet[:,11:17].double()
 native=torch.stack([native[:,k] for k in (0,1,2,1,3,4,2,4,5)],dim=1).reshape(-1,3,3)
 soc=op.B[ix,3:].reshape(-1,3,3).transpose(-1,-2).double()
 plane=int((op.plane[1].bool() & (op.plane[3].reshape(op.plane[1].shape)>0)).sum()) if op.p else 0
 return ids,weights,native,soc,op.B[ix,:3].double(),packet[:,8:11].double(),plane
def action(record,d):
 ids,wt,kn,ks,fs,fn,_=record
 def scatter(x):
  r=torch.zeros_like(d)
  for k in range(4):
   r.index_add_(0,ids[:,k],wt[:,k,None]*x)
  return r
 y=(d[ids]*wt[:,:,None]).sum(1)
 f=lambda K:scatter((K*y[:,None,:]).sum(-1))
 return f(kn),f(ks),f(ks.transpose(1,2)),scatter(fs),scatter(fn)
def stats(g,f):
 a,b=g.flatten(),f.flatten()
 return float(a@b/(a.norm()*b.norm()).clamp_min(1.e-24))
