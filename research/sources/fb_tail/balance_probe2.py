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
  def jt(f):
   return torch.zeros_like(base).index_add_(0,idx.flatten(),(w[:,:,None]*f[:,None,:]).flatten(0,1))[:n]
  def torque(x,f):
   return (x[:,0].double()*f[:,1]-x[:,1].double()*f[:,0]).sum()
  def rms(a):return a.square().mean().sqrt()
  self.history.zero_()
  o._reset_predictor(False)
  o.pcg.solve()
  pcg=be.soft_steps[0].clone()
  assert not self.diag.any().item(),self.diag
  self.ls()
  searched=be.soft_steps[0].clone()
  assert not self.diag.any().item(),self.diag
  native_d=be.solver_steps[0].clone()
  hdx=apply_cloth_matrix_views(self.views,delta[0])[:n]
  alpha=(b[:n]*hdx).sum()/hdx.square().sum().clamp_min(1.e-24)
  cases=[('FB',delta[0]),('PCG8',pcg),('PCG8ls',searched),('nativeLS',searched),('FBmin',delta[0]*alpha)]

  for key,d in cases:
   assert d[n:].abs().max()<1.e-7
   self.inputs.copy_(initial)
   self.save(d.unsqueeze(0),eligible)
   if key=="nativeLS": be.solver_steps[0].copy_(native_d)
   o._reset_predictor(False)
   for f in o.contact_recovery.calls:f()
   rec=self.inputs[slots,17:20]
   rd=native_d if key=='nativeLS' else d
   du=(rd[idx]*w[:,:,None]).sum(1)
   raw=packet[:,8:11]-(H*du[:,None,:]).sum(2)
   dot=(raw*normal).sum(1,keepdim=True)
   tang=raw-normal*dot
   proj=normal*dot.relu()+tang*(mu*dot.relu()/tang.norm(dim=1,keepdim=True).clamp_min(1e-30)).clamp_max(1)
   err=(proj-rec).norm()/rec.norm().clamp_min(1e-12)
   assert err<1e-4,err
   lin=b[:n]-apply_cloth_matrix_views(self.views,d)[:n]
   expected=packet[:,8:11]-(H*(d[idx]*w[:,:,None]).sum(1)[:,None,:]).sum(2)
   correction=jt(rec-expected)
   y=base+d
   self.pos.copy_(y)
   self.inputs[slots,8:11]=rec
   o.assembly.prepare_bulk()
   be.force[o]()
   post=force[:n].clone()
   t=y[:n]
   internal=post-jt(rec)-(self.inertia-t)*(self.mass[:,None]*90000)
   exact=torque(t,post)
   p=torque(t,correction);l=torque(t,lin)
   external=torque(t,jt(rec))
   inertial=torque(t,(t-self.inertia)*(self.mass[:,None]*90000))
   result=dict(alpha=alpha,native_delta=(native_d-searched).norm()/pcg.norm(),frame=self.frame,outer=self.round,method=key,rhs_diff=e,recovery_diff=err,pre_rms=rms(b[:n]),step_rms=rms(d[:n]),linear_rms=rms(lin),projected_rms=rms(lin+correction),post_rms=rms(post),linear_torque=l,projection_torque=p,nonlinear_torque=exact-p-l,post_torque=exact,bulk_torque=torque(t,internal),contact_torque=external,inertial_torque=inertial,lsratio=searched.norm()/pcg.norm(),pre_torque=torque(base[:n],b[:n]),post_shift=torque(t,(t-base[:n])*self.mass[:,None]*90000))
   if self.wr is None:self.wr=csv.DictWriter(self.file,fieldnames=result);self.wr.writeheader()
   self.wr.writerow({k:v.item() if torch.is_tensor(v) else v for k,v in result.items()})
   self.pos.copy_(base)
   assert not self.diag.any().item()
  self.inputs.copy_(initial);force.copy_(b0);self.history.copy_(his)
  if self.predictor is not None:self.predictor.copy_(pred)
  o.assembly.prepare_bulk()
  self.save(delta,eligible)
