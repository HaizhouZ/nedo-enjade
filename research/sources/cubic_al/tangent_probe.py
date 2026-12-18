import sys
from pathlib import Path
if sys.argv[1]=='fb':
 here=Path.cwd()
 sys.path[:]=[s for s in sys.path if Path(s).resolve()!=here]
 sys.path.insert(0,str(here.parent/'official_fb'))
from evaluate import *
from sphere import z,q,v,x,n,zup,body
from enjade import SimulationCfg
out=Path('rollout')
zz=np.load('../long_fb/full.npz')
for key in ['x','b','f']: assert np.array_equal(z[key],zz[key])
bodies=zup(zz['body'])
import csv,os,arena
from bulk_energy import ClothBulkEnergy
dest=Path.cwd().parent/'cubic_primal_dual/stiffness'
@torch.no_grad()
def run(tag):
 pcg=False
 inner=int(tag) if pcg else 8
 cfg=SimulationCfg(dt=1/300,sweeps=1)
 cfg.solver.inner=inner;cfg.solver.linesearch=pcg;cfg.solver.hybrid_dat_coordinates='auto'
 area=arena.Area()
 requested={}
 def record_alloc(frame,event,value):
  if event=='return' and frame.f_code.co_name=='__init__' and frame.f_code.co_filename==arena.__file__:
   obj=frame.f_locals.get('self')
   if hasattr(obj,'address'):requested[obj.address]=max(requested.get(obj.address,0),obj.nbytes)
 sys.setprofile(record_alloc)
 with area:probe=Probe(clip,300,p.margin,gap=p.gap,fb_width=p.fb_width,material=ShellMaterial(thickness=th,young=E,density=400.,bending_modulus=D),stiffness=p.stiffness,friction=p.friction,check_assembly=pcg,hybrid_dat='auto',cold_reseed=True,quadratic=True,solver_cfg=cfg)
 sys.setprofile(None)
 w,o=probe.world,probe.owner
 seed=np.load(out/'settled.npz')
 w.set_kinematics(seed['q'],seed['v']);w.set_targets(np.concatenate([x,bodies[601]]))
 view=torch.from_dlpack
 status,diag=map(view,(o.integration.status,o.assembly.data.diagnostic))
 trial=view(o.integration.trial).view(-1,3)
 h=o.contact.history
 if pcg:
  rhs=view(o.assembly.data.rhs).view(-1,3)[:n]
  def step():o.solve_outer();o.prepare_outer(0)
 else:
  net=LearnedOptimizer().cuda().eval()
  net.load_state_dict(torch.load(f'train/weights_{tag}.pt',map_location='cpu',weights_only=True)['network'])
  state=fb.WorldBatch([AcceptedSample('sphere',p,{'frame':0},probe)],net,1)

  rhs=state.rhs[0][:n]
  def step():state.step(False)
 free=ClothBulkEnergy(o,trial,n)
 saved=np.load('rollout/PCG5x8_settled.npz')['q']
 old=np.load('../nedo-fb-natural-schur-soc-500k/run/rotation/sweep400_500/dist/pcg.npz')
 def reset(k):
  X=np.concatenate([saved[k-2],bodies[k-1]]);Y=np.concatenate([saved[k-3],bodies[k-2]])
  clip.state=X,(X-Y)*300,np.concatenate([x,bodies[k]])
  probe.prepare(k)
  if not pcg:state.prepare([0],[0])
 from nedo.state import History
 from nedo.nn.network import node_features
 outdir=Path('eval/secant/tangent');outdir.mkdir(parents=True,exist_ok=True)
 be=state.backend
 reset(605);step();step()
 graph=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
 chunks=[(arena.chunks[0].address,(16<<30)-area.left)]+[(v.address,requested[v.address]) for v in arena.scratch.values()]
 print('snapshot MB',sum(size for _,size in chunks)/1e6,flush=True)
 assert 2*sum(size for _,size in chunks)<torch.cuda.mem_get_info()[0]*.5
 ext=[state.hist.last_gradient,state.hist.last_update,state.hist.log_scale,be.outputs[o],*be.enabled]
 class Fork:
  def __init__(self):
   self.buf=[torch.empty(size,device='cuda',dtype=torch.uint8) for _,size in chunks]
   self.ex=[torch.empty_like(v) for v in ext]
  def copy(self,restore=False):
   for (addr,size),buf in zip(chunks,self.buf):
    dst,src=(addr,buf.data_ptr()) if restore else (buf.data_ptr(),addr)
    gpu._cuda(arena.c.cudaMemcpyAsync,dst,src,size,arena.c.cudaMemcpyKind.cudaMemcpyDeviceToDevice,torch.cuda.current_stream().cuda_stream)
   for v,s in zip(ext,self.ex):
    (v if restore else s).copy_(s if restore else v)
 early=Fork();now=Fork()
 def get():
  rows=view(h.rows)[0,:int(status[0,1])].long();rows=rows[rows>=0]
  keys=view(h.keys)[0,:2].T[rows].long()
  key=keys[:,0]*(2**32)+(keys[:,1]%(2**32))
  assert len(key.unique())==len(key)
  return rows,key,view(h.state)[0,rows].clone()
 def rms(a):return float(a.double().norm()/n**.5)
 def cos(a,b):return float(torch.nn.functional.cosine_similarity(a.double().flatten(),b.double().flatten(),dim=0))
 def res():
  free.force_only()
  rows,_,lam=get()
  pkt=view(o.assembly.contact_inputs)[0,rows]
  ids=pkt[:,:4].contiguous().view(torch.int32).long();wt=pkt[:,4:8].double()
  mask=(ids>=0)&(ids<n)&(wt!=0)
  def scatter(f):
   a=-free.r[:n].double()
   a.index_add_(0,ids[mask],(wt[:,:,None]*f.double()[:,None])[mask])
   return a
  check=rms(scatter(pkt[:,8:11])-rhs)
  assert check<2e-6+1e-6*rms(rhs),check
  return rms(scatter(lam[:,:3]))
 def features(g,gh,dh,s):
  return node_features(gradient=g,history=History(gh,dh,s),pinned=state.mask)[0][:,:,3:6]
 def validate():
  assert not status[0,2].item() and not diag.any().item() and torch.isfinite(rhs).all()
 def fixed():
  view(h.numeric_slots)[0,-1].zero_()
  be.evaluate_native(o,first=0,refresh=False)
  validate()
  return -state.force().clone()
 def dp(u,v):return (u.double()*v.double()).sum().item()
 def measure(k,j):
  early.copy()
  rows0,keys0,st0=get();xprev=trial.clone()
  graph.replay();validate()
  assert state.result[0].item()
  now.copy()
  rows1,keys1,st1=get();xcur=trial.clone()
  cur=-state.force().clone()
  prev,du,scale=[v.clone() for v in ext[:3]]
  dx=(xcur[:n]-xprev[:n])[None]
  assert rms(dx-du)<2e-8
  orig=res()
  # x-only difference with all state fixed at the new endpoint.
  trial.copy_(xprev);allcur=fixed()
  early.copy(True)
  assert torch.equal(prev,-state.force()) and torch.equal(xprev,trial)
  sk,ix=torch.sort(keys1)
  loc=torch.searchsorted(sk,keys0).clamp_max(len(sk)-1);pick=ix[loc]
  n0=st0[:,4:7];n1=st1[pick,4:7]
  common=(sk[loc]==keys0)&((n0*n1).sum(-1)>.5)
  p0=(st0[:,:3]*n0).sum(-1).clamp_min(0.)
  p1=(st1[pick,:3]*n1).sum(-1).clamp_min(0.)
  # Update only incoming normal multiplier at x0 for persistent contact pairs.
  lam=view(h.state)[0]
  lm=rows0[common]
  lam[lm,:3]=(st0[:,:3]+(p1-p0)[:,None]*n0)[common]
  normal=fixed()
  # Both components, projected into previous tangent plane.
  t=st1[pick,:3]-p1[:,None]*n1
  t=t-(t*n0).sum(1,keepdim=True)*n0
  lam[lm,:3]=(p1[:,None]*n0+t)[common]
  both=fixed()
  # Tangential only: transport the new tangential force and project to the previous normal load's disk.
  mu=view(h.data)[0].T[rows0,12]
  t=t*((mu*p0)/t.norm(dim=1).clamp_min(1.e-30)).clamp_max(1)[:,None]
  lam[lm,:3]=(p0[:,None]*n0+t)[common]
  tangent_only=fixed()
  # Evaluate at x1 using x0's geometry and old multipliers, independently.
  early.copy(True);trial.copy_(xcur);old_at_new=fixed()
  now.copy(True)
  y=cur-prev;move=cur-allcur;dn=normal-prev;dt=both-normal;other=allcur-both
  assert rms(y-move-dn-dt-other)<1e-6+1e-6*rms(y)
  assert torch.equal(cur,-state.force()) and torch.equal(trial,xcur)
  def curvature(a):return dp(dx,a)/max(dp(dx,dx),1.e-40)
  diagrow=dict(frame=k,j=j,match=common.sum().item()/len(rows0),pre=orig,dx=rms(dx),dy=rms(y),motion=rms(move),normal=rms(dn),tangent=rms(dt),geometry=rms(other),cos=cos(y,move),cos_n=cos(dn,move),cos_prev=cos(y,old_at_new-prev),c_raw=curvature(y),c_fixed=curvature(move),c_normal=curvature(dn),c_tangent=curvature(dt),c_tangent_only=curvature(tangent_only-prev),c_geometry=curvature(other),c_clean=curvature(cur-normal),c_old=curvature(old_at_new-prev))
  # Only last_gradient differs. The step proposal and next scale are computed by the same captured network.
  variants={'native':prev,'both':both,'tangent':tangent_only,'half_tangent':torch.lerp(prev,tangent_only,.5),'reverse_tangent':prev-(tangent_only-prev),'shuffle_tangent':prev+(tangent_only-prev).roll(319,1),'repeat':prev}
  branch=[]
  for name,v in variants.items():
   now.copy(True)
   assert torch.equal(cur,-state.force()) and torch.equal(trial,xcur)
   state.hist.last_gradient.copy_(v)
   graph.replay();validate();assert state.result[0].item()
   d=state.hist.last_update
   if name=='native':
    ref=d.clone();pos=trial.clone();r=res()
   after=res()
   if name=='repeat':
    assert torch.equal(d,ref) and torch.equal(trial,pos) and abs(after-r)<1e-7+1e-5*r
   branch.append(dict(frame=k,j=j,variant=name,pre=orig,post=after,rhs=rms(rhs),relstep=rms(d-ref)/max(rms(ref),1e-30),cos=cos(d,ref)))
  return diagrow,branch
 handles=[]
 for label in ['diag','branch']:
  handles.append(open(outdir/f'{label}_{tag}.csv','w',buffering=1))
 for k in range(615,int(os.environ.get('END_FRAME','1200')),20):
  reset(k);i=0
  for j in (5,10,15,30,50):
   while i<j-2:graph.replay();i+=1
   d,b=measure(k,j);i+=2
   if k==615 and j==5:
    dw=csv.DictWriter(handles[0],fieldnames=d);dw.writeheader()
    bw=csv.DictWriter(handles[1],fieldnames=b[0]);bw.writeheader()
   dw.writerow(d);bw.writerows(b)
  print(k,flush=True)
 for f in handles:f.close()
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run(sys.argv[1])
