import sys
from pathlib import Path
if sys.argv[1]=='old':
 here=Path(__file__).resolve().parent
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
dest=Path(__file__).resolve().parent/'eval'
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
  net.load_state_dict(torch.load(('../official_fb/train/weights_500000.pt' if not tag.isdigit() else f'train/weights_{tag}.pt'),map_location='cpu',weights_only=True)['network'])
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
 def stats(k,j):
  if status[0,2].item() or diag.any().item() or (j and not state.result[0].item()):return [k,j,*([float('nan')]*12)]
  free.force_only()
  rows=view(h.rows)[0,:int(status[0,1])].long();rows=rows[rows>=0]
  pkt=view(o.assembly.contact_inputs)[0,rows]
  ids=pkt[:,:4].contiguous().view(torch.int32).long();wt=pkt[:,4:8].double()
  lam=view(h.state)[0,rows,:3].double()
  active=(ids>=0)&(ids<n)&(wt!=0)
  def calc(f):
   a=-free.r[:n].double()
   a.index_add_(0,ids[active],(wt[:,:,None]*f[:,None])[active])
   return a
  a=calc(lam);check=calc(pkt[:,8:11].double())
  b=rhs.double()
  def metrics(f):
   return [f.norm()/n**.5,f.sum(0).norm(),(f[:,1]*trial[:n,0]-f[:,0]*trial[:n,1]).sum().abs()]
  hi=torch.where(wt!=0,ids,-1).amax(1)
  pick=(hi>=n)&(hi<n+2562)&active.any(1)
  normal=view(h.state)[0,rows,4:7].double()
  data=view(h.data)[0].T[rows].double()
  d=(trial[ids.clamp_min(0)].double()*wt[:,:,None]).sum(1)
  depth=data[:,15]-(d*normal).sum(1)
  load=(lam*normal).sum(1).clamp_min(0.)
  presolve=(pkt[:,8:11].double()*normal).sum(1).clamp_min(0.)
  slip=d-data[:,:3]
  v=(slip-normal*(normal*slip).sum(1,keepdim=True)).norm(dim=1)*300
  vals=torch.stack([*metrics(b),*metrics(a),(b-check).norm()/n**.5,load[pick].sum(),presolve[pick].sum(),(v*load)[pick].sum(),depth[pick].clamp_min(0.).max() if pick.any() else depth.new_zeros(()),depth.clamp_min(0.).max() if len(depth) else depth.new_zeros(())]).tolist()
  assert np.isfinite(vals).all()
  return [k,j,*vals]
 reset(605);step();step()
 graph=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
 with open(dest/f'loads_{tag}.csv','w') as file:
  wr=csv.writer(file);wr.writerow('frame outer rms_N net_N abs_torque_Nm applied_rms_N applied_net_N applied_abs_torque_Nm rms_check_N load_N prediction_N load_slip_W depth_m depth_all_m'.split())
  for i,k in enumerate(range(605,1201,10)):
   reset(k)
   assert int(old['frames'][i])==k
   np.testing.assert_allclose(trial[:n].cpu().numpy(),old['initial'][i],rtol=0,atol=2e-7)
   wr.writerow(stats(k,0))
   for j in range(1,16):
    graph.replay()
    if j not in (1,5,15):continue
    row=stats(k,j);wr.writerow(row)
    if not np.isfinite(row[2]):break
   if i%10==0:print(tag,k,flush=True)
   file.flush()
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run(sys.argv[1])
