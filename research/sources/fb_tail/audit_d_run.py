from evaluate import *
from sphere import z,q,v,x,n,zup,body
from enjade import SimulationCfg
import time
out=Path("../merit_audit")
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
 def dump(k,j,name,z):
  st,rows,keys,state,data,cn,ct,packet=op.inputs
  ix=rows[0,:st[0,1].item()].long()
  ix=ix[ix>=0];ix=ix[cn[0,ix]>0]
  pkt=packet[0,ix];h=state[0,ix];info=data[0].T[ix]
  idx=pkt[:,:4].contiguous().view(torch.int32).long().clamp_min(0)
  wgt=pkt[:,4:8,None]
  rel=lambda y:(y[idx]*wgt).sum(1)
  old=op.old[0].reshape(-1,20)[ix]
  same=(keys[0].T[ix]==op.old[1][0].T[ix]).all(1)
  old[~same]=0
  oi=old[:,:4].contiguous().view(torch.int32).long().clamp_min(0)
  od=(step[oi]*old[:,4:8,None]).sum(1)
  ok=old[:,[11,12,13,12,14,15,13,15,16]].reshape(-1,3,3)
  ipt=torch.from_dlpack(I)[0].view(torch.float32)
  args=dict(y=rel(op.prev),du=rel(step),ref=info[:,:3],h=h,info=info[:,[12,13,15]],cn=cn[0,ix],ct=ct[0,ix],f=pkt[:,8:11],K=pkt[:,11:17],same=same,oldf=old[:,8:11],Kdu=(ok@od[...,None]).squeeze(-1),oldn=op.old[2].reshape(-1,3)[ix],oldK=old[:,11:17],od=od,q=ipt[Field.fb_inverse],width=ipt[Field.mesh_width],bulk=energy(op.prev.double()+step)-em,contact=op.metric[0])
  np.savez(out/f'{k}_{j:02}_{name}.npz',score=z,**{k1:t.cpu().numpy() for k1,t in args.items()})
 def test(kind,k,j,budget):
  pause_if_requested(torch.cuda.synchronize)
  torch.cuda.synchronize();st=time.perf_counter()
  base.save();op.snapshot();em.copy_(energy(trial))
  b=rhs.clone();pre=rms(b).item();x0=torch.zeros_like(b)
  init=solve(b)
  step.zero_();step[:n].copy_(init)
  h=apply_cloth_matrix_views(views,step)[:n]
  linear=(rms(h-b)/pre).item();Q=(ip(init,h)*.5-ip(b,init)).item()
  if kind=='quad':
   z,g=ev(init)
   return [pre,*z,linear,Q,1,1,0,(time.perf_counter()-st)*1000]
  history=[];d=x0;g=-b;val=0.;calls=0;stop=0;accepted=0
  for it in range(budget):
   if it==0:direction=init
   else:
    r=-g;aa=[]
    for s,y,rho in reversed(history):
     alpha=(rho*ip(s,r)).float();aa.append(alpha);r=r-alpha*y
    if tag.startswith("scaled"):
     if history:
      s,y,rho=history[-1];gamma=1./(rho*ip(y,y))
     else:gamma=0.01*rms(init)/rms(r).clamp_min(1.e-30)
     direction=r*gamma.float()
    else:direction=solve(r)
    for (s,y,rho),alpha in zip(history,reversed(aa)):
     direction=direction+s*(alpha-(rho*ip(y,direction)).float())
   deriv=ip(direction,g).item()
   if deriv>=0:stop=2;break
   for ls in range(20 if tag.startswith("scaled") else 13):
    a=.5**ls;candidate=d+a*direction
    z,gn=ev(candidate,True);calls+=1
    if it==0 and ls==0 and len(z)>1:dump(k,j,'pcg',z)
    if it==0 and ls==0 and len(z)>1:first.writerow([k,j,kind,z[0],z[1],z[2]])
    if it==0 and ls==0 and j==1:print("first",k,z[:3],flush=True)
    if z[0] <= val+1.e-4*a*deriv:break
   else:
    stop=1;break
   s=candidate-d;y=gn-g;sy=ip(s,y)
   if sy.item()>1e-24:history=(history+[(s,y,sy.reciprocal())])[-8:]
   val=z[0];d=candidate;g=gn;accepted+=1
   if j==1:trace.writerow([k,it+1,calls,z[0],z[1],z[2],a,(time.perf_counter()-st)*1000])
   if z[2]<pre*1e-4:stop=3;break
  if stop in [1,2]:z,g=ev(d);calls+=1
  dump(k,j,"merit",z)
  return [pre,*z,linear,Q,calls,accepted,stop,(time.perf_counter()-st)*1000]
 logfile=open(out/(tag+'.csv'),'w',buffering=1)
 wr=csv.writer(logfile);wr.writerow('frame kind outer pre merit rhs grad mismatch trial_error diag status step_error linear Q calls accepted stop ms'.split())
 trace=csv.writer(open(out/(tag+'_inner.csv'),'w',buffering=1));trace.writerow('frame inner calls merit rhs grad alpha ms'.split())
 first=csv.writer(open(out/(tag+'_start.csv'),'w',buffering=1));first.writerow('frame outer kind merit rhs grad'.split())
 sim.enable_graph()
 for k in range(1,count+1):
  pause_if_requested(torch.cuda.synchronize)
  tar[n:].copy_(targets[k]);status[:,2:].zero_()
  if k%50==0 and k>=650:
   o.contact.history.previous.copy_(o.contact.history.rows)
   o.pcg.inner=inner
   o.begin_frame();o.prepare_outer(1)
   parent.save();o.linesearch=None
   for kind in ['quad','merit']:
    parent.load()
    for j in range(1,int(os.getenv('ROUNDS','30'))+1):
     try:r=test(kind,k,j,int(os.getenv('BUDGET','12')) if j>1 else int(os.getenv('FIRST','60')))
     except (RuntimeError,AssertionError) as exc:
      print('FAIL',kind,k,j,repr(exc),flush=True);break
     wr.writerow([k,kind,j,*r])
     if j in (1,2,5,10,20,30,60,120):print(k,kind,j,np.array(r).round(9))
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
