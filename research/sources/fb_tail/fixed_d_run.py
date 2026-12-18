from evaluate import *
from sphere import z,q,v,x,n,zup,body
from enjade import SimulationCfg
import time
out=Path("../direct_d")
zz=np.load('../long_fb/full.npz')
for key in ['x','b','f']:assert np.array_equal(z[key],zz[key])
bodies=zup(zz['body'])
np.testing.assert_allclose(body,bodies[:len(body)],atol=1e-7)
@torch.no_grad()
def main():
 tag=sys.argv[1];outer,inner,count=map(int,sys.argv[2:5])
 fbmode=tag.startswith('fb')
 cfg=SimulationCfg(dt=1/300,sweeps=1 if fbmode else outer)
 cfg.solver.inner=8;cfg.solver.linesearch=True;cfg.solver.hybrid_dat_coordinates='auto'
 import arena
 area=arena.Area()
 with area:probe=Probe(clip,300,p.margin,gap=p.gap,fb_width=p.fb_width,material=ShellMaterial(thickness=th,young=E,density=400.,bending_modulus=D),stiffness=p.stiffness,friction=p.friction,check_assembly=False,hybrid_dat='auto',cold_reseed=False,quadratic=True,solver_cfg=cfg)
 sim,w,o=probe.sim,probe.world,probe.owner

 import csv
 sys.path.insert(0,str(Path('../merit_unit').resolve()))
 from chain import Contact
 from training.enjade_dual_training import NativeDualTraining
 be=NativeDualTraining([o],quadratic=True)
 op=Contact(o)
 w.set_kinematics(q,v);w.set_targets(np.concatenate([x,bodies[1]]))
 pos,tar,status,diag=[torch.from_dlpack(y) for y in (w.position_data,w.target,o.integration.status,o.assembly.data.diagnostic)]
 targets=torch.tensor(bodies,device='cuda')
 trial=be.trials[0]
 rhs=be.baseline_rhs[0][:n]
 buf=torch.zeros_like(trial)
 zero=torch.zeros_like(trial)
 step=torch.zeros_like(trial)
 from enjade.common.fields import Field
 from training.enjade_matrix import cloth_matrix_views,apply_cloth_matrix_views
 views=cloth_matrix_views(o.assembly.data)
 C=gpu.cudart
 regions=[(arena.chunks[0].address,(16<<30)-area.left)]+area.saved
 regions.extend((a.data_ptr(),a.numel()*a.element_size()) for a in views[1:3])
 print('snapshot MB',sum(b for a,b in regions)/1e6)
 class Image:
  def __init__(self):self.v=[torch.empty(b,device='cuda',dtype=torch.uint8) for a,b in regions]
  def copy(self,restore):
   for (a,b),v0 in zip(regions,self.v):
    dst,src=(a,v0.data_ptr()) if restore else (v0.data_ptr(),a)
    gpu._cuda(C.cudaMemcpyAsync,dst,src,b,C.cudaMemcpyKind.cudaMemcpyDeviceToDevice,torch.cuda.current_stream().cuda_stream)
  def save(self):self.copy(False)
  def load(self):self.copy(True)
 base=Image();parent=Image()
 line=o.linesearch
 assert line is not None
 I=o.integration.integers
 def field(f,num):
  i=I[0,f].item()
  return torch.from_dlpack(o.integration.scalars)[0,i:i+num]
 mass=field(Field.particle_mass,n).double()[:,None]*300**2
 inertia=field(Field.inertia,n*3).view(n,3)
 el=op.elements
 tr,bend=[k[(k[:,0]>=0)&(k[:,1]>=0)&(k[:,0]<n)] for k in el.split([op.tri,len(el)-op.tri])]
 ti=tr[:,:3].long();bi=bend[:,:4].long()
 f=tr.view(torch.float32).double();R=f[:,7:11].reshape(-1,2,2);mat=torch.cat([-R.sum(1,keepdim=True),R],1).transpose(1,2).contiguous()
 mu,lam,al,area0=f[:,[11,14,15,16]].T
 bf=bend.view(torch.float32).double();kb=bf[:,7]*bf[:,11];rest=bf[:,8]
 def dot(a,b):return (a*b).sum(-1)
 def unit(x):return x/x.norm(dim=-1,keepdim=True).clamp_min(1.e-24)
 cross=torch.linalg.cross
 def energy(X):
  X=X[:n].double()
  a,b=(mat@X[ti]).unbind(1);J=cross(a,b).norm(dim=1)
  e0=(mass*(X-inertia).square()).sum()+(area0*(mu*(dot(a,a)+dot(b,b))+lam*(J-al)**2)).sum()
  x0,y0,z0,w0=X[bi].unbind(1)
  l=unit(cross(z0-x0,w0-x0));h=unit(cross(w0-y0,z0-y0))
  angle=torch.atan2(dot(cross(l,h),unit(w0-z0)),dot(l,h))
  return (e0+(kb*(angle-rest).square()).sum())*.5
 rms=lambda a:a[:n].double().square().mean().sqrt()
 ip=lambda a,b:(a.double()*b).sum()
 grad=torch.zeros_like(rhs);em=torch.zeros((),device='cuda',dtype=torch.float64)
 score=torch.empty(8,device='cuda',dtype=torch.float64)
 def evaluate():
  be.soft_steps[0].copy_(step);be.solver_steps[0].copy_(step)
  o._reset_predictor(False);o.finish_outer();o.prepare_outer(0)
  be.force[o]()
  force=be.outputs[o][:n]
  buf.zero_();op.score(step,buf)
  grad.copy_(buf[:n]-force)
  val=energy(op.prev.double()+step)-em+op.metric[0]
  score.copy_(torch.stack([val,rms(force),rms(grad),rms(rhs-force),rms(pos.view(-1,3)-trial),diag.abs().max(),status[0,2],rms(trial-op.prev-step)]))
 def capture(fn):
  g=torch.cuda.CUDAGraph()
  with gpu._suspend_capture_gc(),torch.cuda.graph(g,stream=torch.cuda.current_stream()):fn()
  return g
 graphs={}
 def ev(d,probe=False):
  base.load();step[:n].copy_(d);step[n:].zero_()
  if 'e' not in graphs:
   evaluate();base.load();graphs['e']=capture(evaluate)
  graphs['e'].replay()
  z=score.tolist()
  if probe and (z[5] or z[6] or not np.isfinite(z).all()):return [float("inf")],None
  assert z[4]==0,z
  if z[5] or z[6] or not np.isfinite(z).all():raise RuntimeError(z)
  return z,grad.clone()
 def solve(r):
  base.load();o.pcg.history.zero_();rhs.copy_(r);o._reset_predictor(False);o.pcg.solve()
  ans=be.soft_steps[0][:n].clone()
  assert not diag.any().item()
  return ans
 from fixed_d_ref import Replay,ids
 def fixed(k):
  pause_if_requested(torch.cuda.synchronize)
  base.save();op.snapshot();em.copy_(energy(trial))
  b=rhs.clone();pre=rms(b).item()
  h=o.contact.history;view=torch.from_dlpack
  oldst=view(h.state)[0].clone();oldkey=view(h.keys)[0].T.clone()
  old=field(Field.old_q,len(trial)*3).view(-1,3).double()
  model=Replay.__new__(Replay)
  model.P=trial.double();model.n=n;model.mass=field(Field.particle_mass,len(trial)).double()[:,None]*300**2
  model.tr=tr;model.be=bend
  d=solve(b);z,ng=ev(d)
  slots=view(h.rows)[0,:status[0,1].item()].long()
  slots=slots[slots>=0]
  post=dict(packet=view(o.assembly.contact_inputs)[0,slots],st=view(h.state)[0,slots],data=view(h.data)[0].T[slots])
  keys=view(h.keys)[0].T[slots]
  model.same=(op.old[1][0].T[slots]==keys).all(1)
  model.o=op.old[0].reshape(-1,20)[slots].clone()
  model.o[~model.same]=0
  model.live=(oldkey[slots]==keys).all(1)
  model.no=oldst[slots,4:7].double();model.saved=oldst[slots,:3].double()
  model.i=ids(post['packet']);model.axis=torch.eye(3,device='cuda',dtype=torch.double)[post['st'][:,4:7].abs().argmin(1)]
  inte=view(I)[0].view(torch.float32)
  model.a=dict(old=old,inertia=field(Field.inertia,len(trial)*3).view(-1,3).double(),post=post,inv=inte[Field.fb_inverse].double(),width=inte[Field.mesh_width].double())
  model.base=model.shell(model.P)[0]
  base.load()
  arg=d.double().requires_grad_();outg=torch.empty_like(arg);value=arg.new_empty(())
  def calc():
   with torch.enable_grad():
    val=model.merit(arg)
    gr,=torch.autograd.grad(val,arg)
   outg.copy_(gr);value.copy_(val)
  calc();calc();graph=capture(calc)
  def fn(t):
   arg.copy_(t);graph.replay();return value.item(),outg.clone()
  d=d.double();v,g=fn(d)
  print('check',k,pre,z[1],v,z[0],(rms(g-ng)/rms(ng)).item(),flush=True)
  def inverse(r):
   o.pcg.history.zero_();rhs.copy_(r);o._reset_predictor(False);o.pcg.solve()
   return be.soft_steps[0][:n].double()
  history=[];calls=1;stop=0
  def record(it):
   nz,_=ev(d.float());base.load()
   trace.writerow([k,it,calls,v,nz[0],nz[1],nz[2],rms(g).item(),pre,stop])
  record(0)
  for it in range(1,201):
   r=-g;aa=[]
   for s,y,rho in reversed(history):
    alpha=rho*ip(s,r);aa.append(alpha);r=r-alpha*y
   direction=inverse(r)
   for (s,y,rho),alpha in zip(history,reversed(aa)):
    direction=direction+s*(alpha-rho*ip(y,direction))
   deriv=ip(direction,g).item()
   assert not diag.any().item()
   if deriv>=0:stop=2;break
   for ls in range(30):
    alpha=.5**ls;t=d+alpha*direction
    nv,gn=fn(t);calls+=1
    if nv < v+1.e-4*alpha*deriv:break
   else:stop=1;break
   s=t-d;y=gn-g;sy=ip(s,y)
   if sy.item()>1e-24:history=(history+[(s,y,sy.reciprocal())])[-12:]
   v=nv;d=t;g=gn
   if it in [1,2,5,10,20,50,100,200]:record(it)
   if rms(g).item()<pre*1.e-4:stop=3;break
  if stop:record(it)
  print('last',k,it,stop,v,rms(g).item(),calls,flush=True)
 trace=csv.writer(open(out/(tag+'.csv'),'w',buffering=1));trace.writerow('frame inner calls fixed_merit live_merit rhs live_grad fixed_grad pre stop'.split())
 sim.enable_graph()
 for k in range(1,count+1):
  pause_if_requested(torch.cuda.synchronize)
  tar[n:].copy_(targets[k]);status[:,2:].zero_()
  if k%50==0 and k>=650:
   o.contact.history.previous.copy_(o.contact.history.rows)
   o.pcg.inner=inner
   o.begin_frame();o.prepare_outer(1)
   parent.save();o.linesearch=None
   fixed(k)
   parent.load();o.linesearch=line
   for _ in range(120):o.solve_outer();o.prepare_outer(0)
   if o.final_accept is not None:o.solve_outer(o.final_accept)
   o.commit_frame();o.pcg.inner=8
  else:sim.graph.replay()
  torch.cuda.current_stream().synchronize()
  assert not status[0,2].item() and not diag.any().item(),(k,status,diag)
  if k%200==0:print('frame',k,flush=True)
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):main()
