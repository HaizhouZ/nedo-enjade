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
  net.load_state_dict(torch.load(f'../cubic_al/train/weights_{tag}.pt',map_location='cpu',weights_only=True)['network'])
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
 def obs(k,j):
  free.force_only()
  rows=view(h.rows)[0,:int(status[0,1])].long();rows=rows[rows>=0]
  pkt=view(o.assembly.contact_inputs)[0,rows]
  ids=pkt[:,:4].contiguous().view(torch.int32).long()
  wt=pkt[:,4:8].double()
  normals=view(h.state)[0,rows,4:7].double()
  lam=view(h.state)[0,rows,:3].double()
  good=(ids>=0)&(ids<n)&(wt!=0)
  def r(f):
   a=-free.r[:n].double()
   a.index_add_(0,ids[good],(wt[:,:,None]*f.double()[:,None])[good])
   return a
  norm=lambda t:t.norm()/n**.5*1000
  H=pkt[:,11:17][:,[0,1,2,1,3,4,2,4,5]].double().view(-1,3,3)
  kn=((H@normals[...,None]).squeeze(-1)*normals).sum(1)
  K=(kn.square().sum()/(kn>1e-4).sum().clamp_min(1)).sqrt()
  rr=r(lam);b=rhs.double()
  vals=torch.stack([norm(rr),norm(b),K,norm(b-rr),norm(b-r(pkt[:,8:11]))]).tolist()
  assert vals[4] < .002+vals[1]*1e-6 and np.isfinite(vals).all(),vals
  return [k,j,*vals]
 reset(605);step();step()
 graph=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
 levels=list(map(int,os.environ.get('LEVELS','500000,250000,200000,125000,1000000').split(',')))
 with open(Path('../cubic_al/eval')/f"compare_a_{tag}_{levels[0]}.csv",'w',buffering=1) as f:
  wr=csv.writer(f);wr.writerow('a frame j R rhs K diff check'.split())
  for a in levels:
   state.al_headers[0].fill_(a)
   for i,k in enumerate(range(605,1201,10)):
    if k%20!=15:continue
    reset(k)
    assert state.al_headers[0].item()==a and int(old['frames'][i])==k
    np.testing.assert_allclose(trial[:n].cpu().numpy(),old['initial'][i],rtol=0,atol=2e-7)
    for j in range(201):
     if j:
      graph.replay()
      if status[0,2].item() or diag.any().item() or not state.result[0].item():break
     if j in [0,1,3,5,10,15,20,30,50,100,200]:wr.writerow([a,*obs(k,j)])
   print(a,flush=True)
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run(sys.argv[1])
