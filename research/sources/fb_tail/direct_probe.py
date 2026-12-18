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
  import numpy as np
  from nedo.nn.network import LearnedOptimizer
  self.other=LearnedOptimizer().cuda().eval()
  self.other.load_state_dict(torch.load('../merit_unit/train500/weights_230000.pt',map_location='cpu',weights_only=True)['network'])
  z=np.load('../spatial_modes/basis.npz')
  self.U=torch.as_tensor(z['U'],device='cuda',dtype=torch.float32).contiguous()
  self.sqrtD=torch.as_tensor(z['D'],device='cuda',dtype=torch.float32).sqrt()[None,:,None]
  self.prefix=str(filename)[:-4]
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
  s=self.state
  other,_=self.other(gradient=-b0[:n].unsqueeze(0),history=s.hist,pinned=s.mask,graph=s.graph)
  self.history.zero_()
  o._reset_predictor(False)
  o.pcg.solve()
  pcg=be.soft_steps[0].clone()
  assert not self.diag.any().item()
  self.ls()
  searched=be.soft_steps[0].clone()
  assert not self.diag.any().item()
  if self.frame>600:
   r=pcg[:n]
   hr=apply_cloth_matrix_views(self.views,pcg)[:n]
   diag=self.views[3][:3*n,3:6].reshape(n,3,3)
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
   from pathlib import Path
   dst=Path(self.prefix+'_%04d_%02d.npz'%(self.frame,self.round))
   tmp=dst.with_suffix('.tmp.npz')
   np.savez(tmp,row=cpu(row[use].int()),col=cpu(col[use].int()),blocks=cpu(blocks[use]),diag=cpu(diag),mass=cpu(self.mass),r=cpu(r),hr=cpu(hr),rhs=cpu(b[:n]),xyz=cpu(base[:n]),fb=cpu(delta[0,:n]),new=cpu(other[0]),ls=cpu(searched[:n]),rhs_err=float(e))
   tmp.replace(dst)
  self.inputs.copy_(initial);force.copy_(b0);self.history.copy_(his)
  if self.predictor is not None:self.predictor.copy_(pred)
  self.save(delta,eligible)
 def finish(self):pass
