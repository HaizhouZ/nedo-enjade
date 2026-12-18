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
 with area:probe=Probe(clip,300,p.margin,gap=p.gap,fb_width=p.fb_width,material=ShellMaterial(thickness=th,young=E,density=400.,bending_modulus=D),stiffness=p.stiffness,friction=p.friction,check_assembly=pcg,hybrid_dat='auto',cold_reseed=True,quadratic=True,solver_cfg=cfg)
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
  net.load_state_dict(torch.load('../official_fb/train/weights_500000.pt',map_location='cpu',weights_only=True)['network'])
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
 from enjade.common.fields import Field
 inv=view(o.integration.integers)[0,Field.fb_inverse].view(torch.float32)
 print(tag,'inverse',inv.item(),'width',p.fb_width,flush=True)
 def packet():
  rows=view(h.rows)[0,:int(status[0,1])].long();rows=rows[rows>=0]
  pkt=view(o.assembly.contact_inputs)[0,rows]
  ids=pkt[:,:4].contiguous().view(torch.int32).long();wt=pkt[:,4:8]
  lam=view(h.state)[0,rows]
  data=view(h.data)[0].T[rows]
  hi=torch.where(wt!=0,ids,-1).amax(1)
  pick=(hi>=n)&(hi<n+2562)
  norm=lam[:,4:7]
  y=(trial[ids.clamp_min(0)]*wt[:,:,None]).sum(1)
  dep=data[:,15]-(y*norm).sum(1)
  damp=data[:,13]
  inc=(norm*lam[:,:3]).sum(1).clamp_min(0.)
  rho=view(o.contact.compliance).reshape(-1)[rows]*inv
  fn=(pkt[:,8:11]*norm).sum(1)
  H=pkt[:,11:17][:,[0,1,2,1,3,4,2,4,5]].view(-1,3,3)
  K=(norm*(H@norm[:,:,None]).squeeze(-1)).sum(1)
  ns=((y-data[:,:3])*norm).sum(1)
  return torch.stack([pick,dep,inc,rho,lam[:,7],fn,K,damp,ns],1)
 reset(605);step();step()
 graph=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
 def table():
  rows=view(h.rows)[0,:int(status[0,1])].long();rows=rows[rows>=0]
  pkt=view(o.assembly.contact_inputs)[0,rows]
  keys=view(h.keys)[0,:2].T[rows].long()
  key=keys[:,0]*(2**32)+(keys[:,1]%(2**32))
  f=pkt[:,8:11].double()
  ids=pkt[:,:4].contiguous().view(torch.int32).long()
  wt=pkt[:,4:8].double()
  assert len(key.unique())==len(key)
  return key,f,ids,wt
 def scatter(a,mask):
  key,f,ids,wt=a
  i=(ids>=0)&(ids<n)&(wt!=0)&mask[:,None]
  r=torch.zeros((n,3),dtype=torch.double,device='cuda')
  r.index_add_(0,ids[i],(wt[:,:,None]*f[:,None])[i])
  return r
 def rms(x):return float(x.double().norm()/n**.5)
 result=[]
 for k in range(615,1200,20):
  reset(k)
  for j in range(1,16):
   if j not in (1,5,10,15):graph.replay();continue
   a=table();prev=rhs.double().clone()
   free.force_only();bulk=free.r[:n].double().clone()
   graph.replay()
   assert state.result[0].item() and not status[0,2].item() and not diag.any().item()
   b=table()
   free.force_only();db=bulk-free.r[:n].double()
   keys,ix=torch.sort(a[0])
   loc=torch.searchsorted(keys,b[0]).clamp_max(len(keys)-1)
   live=(keys[loc]==b[0])
   prior=ix[loc[live]]
   old=torch.zeros_like(a[0],dtype=torch.bool);old[prior]=True
   change=scatter(b,~live)-scatter(a,~old)
   persist=scatter(b,live)-scatter(a,old)
   delta=rhs.double()-prev
   check=rms(delta-db-change-persist)
   assert check<2e-6,check
   u=b[1][~live].square().sum()+a[1][~old].square().sum()
   v=(b[1][live]-a[1][prior]).square().sum()
   result.append([k,j,int((~live).sum()),int((~old).sum()),int(live.sum()),float(u/(u+v)),rms(change),rms(persist),rms(db),rms(delta),check])
 with open(dest/'regularity'/f'{tag}_refresh.csv','w') as f:
  wr=csv.writer(f);wr.writerow('frame step new lost kept changed_share changed_rms kept_rms bulk_rms dg check'.split());wr.writerows(result)
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run(sys.argv[1])
