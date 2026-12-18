import torch,csv
from training.enjade_matrix import apply_cloth_matrix_views,cloth_matrix_views
from enjade.common.fields import Field
class Check:
 def __init__(self,o,state,linesearch,filename):
  self.o=o;self.be=state.backend;self.ls=linesearch;self.state=state
  self.rows=torch.from_dlpack(o.contact.history.rows)[0]
  self.inputs=torch.from_dlpack(o.assembly.contact_inputs)[0]
  self.normals=torch.from_dlpack(o.contact.history.state)[0,:,4:7]
  self.mu=torch.from_dlpack(o.contact.history.data)[0,12]
  self.pos=torch.from_dlpack(o.integration.positions).view(-1,3)
  self.status=torch.from_dlpack(o.integration.status)
  self.diag=torch.from_dlpack(o.assembly.data.diagnostic)
  self.views=cloth_matrix_views(o.assembly.data)
  self.file=open(filename,'w',buffering=1);self.wr=None
  self.n=state.n
  I=o.integration.integers
  assert not I[0,Field.freeze_friction_recovery].item()
  def array(f,num):
   i=I[0,f].item()
   return torch.from_dlpack(o.integration.scalars)[0,i:i+num]
  self.mass=array(Field.particle_mass,self.n)
  self.old=array(Field.old_q,self.n*3).view(-1,3)
  self.inertia=array(Field.inertia,self.n*3).view(-1,3)
  self.history=torch.from_dlpack(o.pcg.history)
  self.predictor=None if o.contact.predictor_flags is None else torch.from_dlpack(o.contact.predictor_flags)
  self.save=state.backend.load_proposal
  self.entries=[]
 def fork(self,delta,eligible):
  o=self.o;be=self.be;n=self.n
  force=be.outputs[o];b0=force.clone();trial=be.trials[0]
  assert torch.equal(self.pos,trial)
  initial=self.inputs.clone();base=trial.clone()
  his=self.history.clone()
  if self.predictor is not None:pred=self.predictor.clone()
  for arr,clean in self.state.samples[0].probe.assembly_scratch:arr.copy_(clean)
  o.contact.history.order_rank.fill_(-1)
  o.contact.history.control[0,3:4].fill_(1)
  for f in o.assembly.refresh:f()
  o.pcg.initialize()
  o.assembly()
  assert not self.diag.any().item(),self.diag
  b=be.baseline_rhs[0].clone()
  e=(b[:n]-b0[:n]).norm()/b0[:n].norm()
  if e>1.e-4:raise ValueError(('rhs mismatch',self.frame,e.item()))
  rows=self.rows[:self.status[0,1].item()];slots=rows[rows>=0].long()
  packet=initial[slots]
  idx=packet[:,:4].contiguous().view(torch.int32).long()
  w=packet[:,4:8].masked_fill(idx<0,0)
  idx=idx.clamp_min(0)
  H=packet[:,[11,12,13,12,14,15,13,15,16]].view(-1,3,3)
  normal=self.normals[slots];mu=self.mu[slots,None]
  r=torch.zeros_like(base)
  r[:n,0]=-base[:n,1];r[:n,1]=base[:n,0]
  m=self.mass.double()
  hr=apply_cloth_matrix_views(self.views,r)[:n].double()
  rr=r[:n].double()
  mr2=(m[:,None]*rr.square()).sum()
  norm=mr2*90000
  ray=(rr*hr).sum()/norm
  diag=self.views[3][:3*n,3:6].reshape(n,3,3).double()
  mean=(diag.diagonal(dim1=1,dim2=2)/m[:,None]).mean()/90000
  cos=ray*norm/(mr2*(hr.square()/m[:,None]).sum()).sqrt()
  dr=(r[idx].double()*w.double()[:,:,None]).sum(1)
  kh=(H.double()@dr.unsqueeze(-1)).squeeze(-1)
  nk=normal.double()
  cn=(kh*nk).sum(1)*(dr*nk).sum(1)
  ct=(kh*dr).sum(1)-cn
  sphere=(((idx>=13005)&(idx<15567)&(w!=0)).any(1))
  ground=((idx>=15567)&(w!=0)).any(1)
  data=dict(frame=self.frame,outer=self.round,ratio=ray,trace_mean=mean,cos=cos,rhs_error=e,
     normal=cn.sum()/norm,tangent=ct.sum()/norm,sphere_t=ct[sphere].sum()/norm,ground_t=ct[ground].sum()/norm,
     other_t=ct[~(sphere|ground)].sum()/norm,bulk=ray-1-(cn+ct).sum()/norm)
  if self.wr is None:self.wr=csv.DictWriter(self.file,fieldnames=data);self.wr.writeheader()
  self.wr.writerow({k:v.item() if torch.is_tensor(v) else v for k,v in data.items()})
  if self.frame in [650,750,900,1050]:
   import numpy as np
   rows,meta,coeff,inv=self.views
   bounds=rows.flatten()[:4*n].reshape(n,4)[:,:2].long()
   count=bounds[:,1]-bounds[:,0]
   row=torch.repeat_interleave(torch.arange(n,device=r.device),count)
   at=torch.arange(len(row),device=r.device)+(bounds[:,0]-count.cumsum(0)+count)[row]
   col,ref=meta[at,:2].long().T
   a=torch.arange(3,device=r.device)
   offs=torch.where((ref[:,None,None]&1)!=0,a[None,:].T+3*a,a*1+3*a[:,None])
   sym=torch.tensor([[0,1,2],[1,3,4],[2,4,5]],device=r.device)
   offs=torch.where((ref[:,None,None]&2)!=0,sym,offs)
   blocks=coeff.flatten()[(ref[:,None,None]>>2)+offs]
   use=(col>=0)&(col<n)
   def cpu(t):return t.cpu().numpy()
   np.savez('../rotation_spectrum/%d_%d.npz'%(self.frame,self.round),row=cpu(row[use].int()),col=cpu(col[use].int()),blocks=cpu(blocks[use]),diag=cpu(diag),mass=cpu(m),r=cpu(rr),hr=cpu(hr))
  self.inputs.copy_(initial);force.copy_(b0);self.history.copy_(his)
  if self.predictor is not None:self.predictor.copy_(pred)
  self.save(delta,eligible)
