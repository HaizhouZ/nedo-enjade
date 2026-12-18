"""Run PD and FB500 from one common settled sphere, measuring current trial in both."""
import os,sys,csv
from pathlib import Path
here=Path(__file__).resolve().parent
tag=sys.argv[1]
baseline=tag=='old'
if baseline:
 sys.path[:]=[s for s in sys.path if Path(s).resolve()!=here]
 sys.path.insert(0,str(here.parent/'official_fb'))
from evaluate import *
from sphere import q,v,x,n,zup
from enjade import SimulationCfg
import arena
import enjade
assert Path(enjade.__file__).resolve().is_relative_to((here/'.enjade-training').resolve())!=baseline
dest=here/'eval'
bodies=zup(np.load('../long_fb/full.npz')['body'])
@torch.no_grad()
def run():
 cfg=SimulationCfg(dt=1/300,sweeps=1)
 cfg.solver.inner=8;cfg.solver.linesearch=False;cfg.solver.hybrid_dat_coordinates='auto'
 area=arena.Area()
 with area:probe=Probe(clip,300,p.margin,gap=p.gap,fb_width=p.fb_width,material=ShellMaterial(thickness=th,young=E,density=400.,bending_modulus=D),stiffness=p.stiffness,friction=p.friction,check_assembly=False,hybrid_dat='auto',cold_reseed=False,quadratic=False,solver_cfg=cfg)
 w,o=probe.world,probe.owner
 seed=np.load('rollout/settled.npz')
 w.set_kinematics(seed['q'],seed['v'])
 w.set_targets(np.concatenate([x,bodies[601]]))
 view=torch.from_dlpack
 tar,status,diag,vel=map(view,(w.target,o.integration.status,o.assembly.data.diagnostic,w.velocity))
 targets=torch.tensor(bodies,device='cuda')
 net=LearnedOptimizer().cuda().eval()
 ck='../official_fb/train/weights_500000.pt' if baseline else f'train/weights_{tag}.pt'
 net.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True)['network'])
 state=fb.WorldBatch([AcceptedSample('sphere',p,{'frame':0},probe)],net,1)
 be=state.backend;trial=be.trials[0];h=o.contact.history
 metrics=torch.empty(16,2,device='cuda',dtype=torch.double)
 pos=torch.empty(1201,n,3,device='cuda')
 pos[0].copy_(torch.from_numpy(seed['q'][:n]))
 from slip_diag import Meter
 meter=Meter(o,1200,15)
 speeds=[]
 ok=torch.ones((),device='cuda',dtype=torch.bool)
 j=torch.zeros(1,device='cuda',dtype=torch.long)
 def read():
  b=state.rhs[0][:n].double()
  metrics.index_copy_(0,j,torch.stack([b.norm()/n**.5,b.sum(0).norm()])[None])
  j.add_(1)
 def start():
  ok.fill_(True);j.zero_()
  h.previous.copy_(h.rows);o.begin_frame();be.evaluate_native(o,first=1)
  read()
 def step():
  state.step(False);ok.logical_and_(state.result[0].bool());read()
 def capture(fn):
  g=torch.cuda.CUDAGraph()
  with gpu._suspend_capture_gc(),torch.cuda.graph(g,stream=torch.cuda.current_stream()):fn()
  return g
 error=None;last=600
 with open(dest/f'long_{tag}.csv','w') as f:
  wr=csv.writer(f);wr.writerow('frame outer rms_N net_N'.split())
  for k in range(601,1801):
   tar[n:].copy_(targets[k]);status[:,2:].zero_()
   if k==601:
    start();step();step()
    g1=capture(start);g2=capture(step);g3=capture(o.commit_frame)
   else:g1.replay()
   for _ in range(13 if k==601 else 15):g2.replay()
   pos[k-600].copy_(trial[:n])
   g3.replay()
   vals=metrics.cpu().numpy()
   assert j.item()==16
   maxspeed=vel[:n].norm(dim=1).max().item()
   assert meter.i.item()==(k-600)*15
   speeds.append(maxspeed)
   if status[0,2].item() or diag.any().item() or not ok.item() or not np.isfinite(vals).all() or not np.isfinite(maxspeed) or maxspeed>100:
    error=dict(frame=k,status=status.tolist(),diag=diag.tolist(),maxspeed=maxspeed,valid=ok.item())
    break
   for i,row in enumerate(vals):wr.writerow([k,i,*row])
   last=k
   if k%100==0:print(k,vals[-1].tolist(),flush=True)
 a=pos[:last-599,:,:2].cpu().double().numpy().reshape(-1,5,2601,2)
 xy=a[...,0]+1j*a[...,1];angles=np.rad2deg(np.unwrap(np.angle((xy*xy[:1].conj()).sum(-1)),axis=0))
 np.save(dest/f'long_angle_{tag}.npy',angles)
 result=dict(tag=tag,last=last,error=error,angle_deg=float(angles[600].mean()) if last>=1200 else None,final_deg=float(angles[-1].mean()) if last==1800 else None, maxspeed=max(speeds))
 if last>=1200:
  z=meter.data[:600,-1,0].double().sum(0)
  result['slip']=float(z[5]/z[1])
 np.save(dest/f'long_pos_{tag}.npy',pos[:last-599].cpu().numpy())
 (dest/f'long_{tag}.json').write_text(json.dumps(result,indent=2))
 print(result)
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run()
