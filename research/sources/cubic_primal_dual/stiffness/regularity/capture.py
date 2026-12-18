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
 be=state.backend
 reset(605);step();step()
 graph=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
 def evaluate():
  be.evaluate_native(o,first=0,refresh=False)
  return rhs.double().clone()
 def rms(t):return float(t.double().norm()/n**.5)
 def read():
  rows=view(h.rows)[0,:int(status[0,1])].long();rows=rows[rows>=0]
  return view(o.assembly.contact_inputs)[0,rows,8:11].double(),view(h.state)[0,rows,4:7].double()
 result=[]
 dest2=dest/'regularity'
 for k in range(615,1200,20):
  reset(k)
  for j in range(15):
   if j not in (0,4,9,14):
    graph.replay();continue
   assert not status[0,2].item() and not diag.any().item()
   original=trial[:n].clone()
   history=view(h.state).clone()
   ref=rhs.double().clone()
   zero=evaluate()
   shift=rms(zero-ref)
   g=state.force()
   dx,_=net(gradient=-g,history=state.hist,pinned=state.mask,graph=state.graph)
   d=dx[0].clone()
   z=packet()
   force0,norm=read()
   rows=view(h.rows)[0,:int(status[0,1])].long();rows=rows[rows>=0]
   pkt=view(o.assembly.contact_inputs)[0,rows]
   ids=pkt[:,:4].contiguous().view(torch.int32).long();wt=pkt[:,4:8]
   delta=torch.zeros_like(trial)
   delta[:n]=d
   dp=-(delta[ids.clamp_min(0)].double()*wt[:,:,None]*norm[:,None,:]).sum((1,2))
   def at(v):
    trial[:n].copy_(original+v*d)
    out=evaluate()
    return out-zero
   entry=[]
   for v in (.125,.25,.5,1.0):
    minus=at(-v)
    plus=at(v)
    entry.append([k,j+1,v,shift,rms(d),rms(zero),rms(plus),rms(minus),rms(plus+minus)*.5,rms(plus-minus)*.5])
   force1,_=read()
   trial[:n].copy_(original)
   chk=evaluate()
   assert torch.equal(history,view(h.state))
   assert rms(chk-zero)<1.e-6,(k,j,rms(chk-zero))
   graph.replay()
   assert state.result[0].item() and not status[0,2].item() and not diag.any().item()
   err=rms(trial[:n]-(original+d))
   for a in entry:
    a.extend([rms(rhs.double()-ref),rms(rhs.double()-zero-plus),err])
    result.append(a)
   if tag=='fb':
    df=force1-force0
    fn=(df*norm).sum(1)
    dt=(df-fn[:,None]*norm).norm(dim=1)
    vals=torch.cat([z.double(),dp[:,None],fn[:,None],dt[:,None]],1)
    vals=vals[(z[:,3]>0)&(z[:,4]>0)]
    np.save(dest2/f'packet{k}_{j+1}.npy',vals.cpu().numpy().astype(np.float32))
  if k%100==15:print(tag,k,entry[-1],flush=True)
 with open(dest2/f'{tag}_rhs.csv','w') as f:
  wr=csv.writer(f);wr.writerow('frame step scale check d r0 forward backward even odd total refresh err'.split());wr.writerows(result)
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run(sys.argv[1])
