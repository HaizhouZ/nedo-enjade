import torch,csv
from nedo.nn.network import LearnedOptimizer
from nedo.state import History
from enjade.common.fields import Field
def dot(a,b):return (a*b).sum(-1)
def norm(a):return a.norm(dim=-1)
def tangent(a,n):return a-dot(a,n)[:,None]*n
def cos(a,b):return (a*b).sum()/(a.norm()*b.norm()).clamp_min(1e-25)
class ProbeF:
 def __init__(self,o,state,fn):
  self.state=state;self.o=o;self.be=state.backend
  self.net=LearnedOptimizer().cuda().eval()
  self.net.load_state_dict(state.net.state_dict())
  self.f=open(fn,'w',buffering=1);self.writer=None
  h=o.contact.history
  self.rows,self.st,self.data,self.inp,self.status,self.pos=[torch.from_dlpack(y)[0] for y in (h.rows,h.state,h.data,o.assembly.contact_inputs,o.integration.status,o.integration.positions)]
  self.n=state.n
  print('law',o.integration.integers[0,Field.contact_normal_form].item(),'predictor',o.contact.predictor_flags is not None)
 def before(self):
  h=self.state.hist
  self.h=History(*(v.clone() for v in (h.last_gradient,h.last_update,h.log_scale)))
  self.pre=-self.state.force().clone()
 def measure(self,k,r):
  n=self.n;state=self.state;be=self.be;o=self.o
  trial=be.trials[0];assert torch.equal(trial,self.pos)
  full=be.outputs[o].clone()
  sr=self.rows[:self.status[1].item()];s=sr[sr>=0].long()
  packet=self.inp[s];normal=self.st[s,4:7];lam=self.st[s,:3];episode=self.st[s,7]
  mu=self.data[12].clone()
  keep=self.inp.clone()
  self.data[12].zero_()
  for fn in o.contact.response_calls[0]:fn()
  be.force[o]()
  zero=be.outputs[o].clone()
  f=packet[:,8:11];f0=self.inp[s,8:11]
  self.data[12].copy_(mu)
  law=torch.from_dlpack(o.integration.integers)[0,Field.contact_normal_form]
  assert law.item()==-2
  law.fill_(2)
  for fn in o.contact.response_calls[0]:fn()
  renewed=self.inp[s,8:11]
  law.fill_(-2)
  self.inp.copy_(keep);be.outputs[o].copy_(full)
  idx=packet[:,:4].contiguous().view(torch.int32).long()
  weights=packet[:,4:8].masked_fill(idx<0,0)
  idx=idx.clamp_min(0)
  hi=idx.masked_fill(weights==0,0).amax(1)
  ball=(hi>=n)&(hi<n+2562);floor=hi>=n+2562;cloth=hi<n
  def scatter(V):return torch.zeros_like(trial).index_add_(0,idx.flatten(),(weights[:,:,None]*V[:,None,:]).flatten(0,1))[:n]
  def torque(a):return (trial[:n,0].double()*a[:,1]-trial[:n,1].double()*a[:,0]).sum()
  jt=scatter(tangent(f,normal))
  slip=tangent((trial[idx]*weights[:,:,None]).sum(1)-self.data[:3,s].T,normal)*300.
  tang=f-f0
  g=full[:n];z=zero[:n];fr=g-z;sp=scatter(tang*ball[:,None]);dx=state.hist.last_update[0]
  vt=trial[:n];rot=torch.stack([-vt[:,1],vt[:,0],torch.zeros_like(vt[:,0])],1)
  result=dict(frame=k,outer=r,count=s.numel(),isolation_error=(jt-fr).norm()/fr.norm(),normal_change=dot(tang,normal).abs().max(),mu=mu[s].mean(),full_rms=g.square().mean().sqrt(),mu0_rms=z.square().mean().sqrt(),friction_rms=fr.square().mean().sqrt(),sphere_rms=sp.square().mean().sqrt(),full_t=torque(g),mu0_t=torque(z),friction_t=torque(fr),cos_full_rot=cos(g,rot),cos_mu0_rot=cos(z,rot),cos_full_mu0=cos(g,z),cos_full_nosphere=cos(g,g-sp),full_logstep=(g*dx).sum(),friction_logstep=(fr*dx).sum(),sphere_logstep=(sp*dx).sum())
  prior=dot(lam,normal).clamp_min(0)
  cap=prior*mu[s]*episode
  capforce=tang*torch.minimum(torch.ones_like(cap),cap/norm(tang).clamp_min(1e-24))[:,None]
  renewed_t=tangent(renewed,normal)
  inc=tangent(lam,normal)*episode[:,None]
  assert dot(renewed-f,normal).abs().max()<1e-4
  for name,mask in [('sphere',ball),('ground',floor),('cloth',cloth)]:
   def su(x):return x[mask].sum()
   def add(**kw):result.update({name+'_'+a:b for a,b in kw.items()})
   mag=norm(tang);power=dot(tang,slip);sl=norm(slip)
   fresh=(prior<=0)&(dot(f,normal)>1e-6)
   add(freshload=su(dot(f,normal)*fresh),postload=su(dot(f,normal).clamp_min(0)),fresh_t=torque(scatter(renewed_t*(fresh*mask)[:,None])),renewed_t=torque(scatter(renewed_t*mask[:,None])),cap_t=torque(scatter(capforce*mask[:,None])),fresh_ft=su(norm(renewed_t)*fresh),fresh_actual_ft=su(mag*fresh),renewed_ft=su(norm(renewed_t)),over_count=su((mag>cap+1e-6).float()))
   add(t=torque(scatter(tang*mask[:,None])),normal_t=torque(scatter(f0*mask[:,None])),ft=su(mag),cap=su(cap),over=su((mag-cap).clamp_min(0)),workrate=su(power),positive=su(power.clamp_min(0)),opposing=su((-power).clamp_min(0)),loaded=su((prior>0).float()),slip_n=su(prior*sl),normal_load=su(prior),zero_prior=su(((prior==0)&(dot(f,normal)>1e-6)).float()),mu0_ft=su(norm(tangent(f0,normal))),incoming_ft=su(norm(tangent(lam,normal))*episode),incoming_t=torque(scatter(tangent(lam,normal)*(episode*mask)[:,None])))
  alt=dict(renewed=z+scatter(renewed_t),capped=z+scatter(capforce),incoming=z+scatter(inc))
  for name,t in alt.items():
   result[name+'_full_t']=torque(t)
   result[name+'_rot_cos']=cos(t,rot)
   result[name+'_rms']=t.square().mean().sqrt()
  with torch.enable_grad():
   dd,h=self.net(gradient=self.pre,pinned=state.mask,history=self.h,graph=state.graph)
   ps=list(self.net.named_parameters())
   result['dxerr']=(dd.detach()[0]-dx).norm()/dx.norm()
   def backward(seed):
    grads=torch.autograd.grad(dd,[p for _,p in ps],-seed[None],retain_graph=True)
    return {t:torch.cat([v.flatten() for (a,_),v in zip(ps,grads) if (a.split('.')[0] if a.startswith(('scale_head','direction_head')) else 'shared')==t]) for t in ('direction_head','scale_head','shared')}
   total=backward(g)
   for name,seed in [('mu0',z),('nosphere',g-sp),('rotate',rot),*alt.items()]:
    test=backward(seed)
    for head in total:
     key=name+'_'+head
     result[key+'_cos']=cos(total[head],test[head])
     result[key+'_change']=(total[head]-test[head]).norm()/total[head].norm().clamp_min(1e-25)
  if self.writer is None:self.writer=csv.DictWriter(self.f,fieldnames=result);self.writer.writeheader()
  self.writer.writerow({k:v.item() if torch.is_tensor(v) else v for k,v in result.items()})
