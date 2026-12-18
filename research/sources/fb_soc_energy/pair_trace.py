from evaluate import *
from sphere import z,q,v,x,n,zup,body
from enjade import SimulationCfg
from enjade.common.fields import Field
from bulk import Free
import arena
bodies=zup(np.load('../long_fb/full.npz')['body'])
saved=np.load('rollout/PCG5x8_settled.npz')['q']
view=torch.from_dlpack
@torch.no_grad()
def run(kind):
 pcg=kind=='pcg'
 cfg=SimulationCfg(dt=1/300,sweeps=1)
 cfg.solver.inner=8;cfg.solver.linesearch=True;cfg.solver.hybrid_dat_coordinates='auto'
 area=arena.Area()
 with area:probe=Probe(clip,300,p.margin,gap=p.gap,fb_width=p.fb_width,material=ShellMaterial(thickness=th,young=E,density=400.,bending_modulus=D),stiffness=p.stiffness,friction=p.friction,check_assembly=pcg,hybrid_dat='auto',cold_reseed=True,quadratic=True,solver_cfg=cfg)
 w,o=probe.world,probe.owner
 seed=np.load('rollout/settled.npz')
 w.set_kinematics(seed['q'],seed['v']);w.set_targets(np.concatenate([x,bodies[601]]))
 h=o.contact.history
 status=view(o.integration.status);diag=view(o.assembly.data.diagnostic)
 trial=view(o.integration.trial).view(-1,3)
 I=view(o.integration.integers)[0];S=view(o.integration.scalars)[0]
 mass=S[int(I[Field.particle_mass]):][:n,None]
 inertia=S[int(I[Field.inertia]):][:3*n].view(n,3)
 if pcg:
  free=Free(o)
  def step():
   o.solve_outer();o.prepare_outer(0)
 else:
  from native_ls import NativeSearch
  net=LearnedOptimizer().cuda().eval()
  net.load_state_dict(torch.load('train/weights_500000.pt',map_location='cpu',weights_only=True)['network'])
  net.forward=torch.compile(net.forward,fullgraph=True,dynamic=False,options={'triton.cudagraphs':False})
  state=fb.WorldBatch([AcceptedSample('sphere',p,{'frame':0},probe)],net,1)
  state.search=NativeSearch(o,probe)
  op=state.local.contacts[o];free=op.free
  def step():state.step(False)
 def snapshot():
  free()
  rows=view(h.rows)[0,:int(status[0,1])].long();rows=rows[rows>=0]
  pkt=view(o.assembly.contact_inputs)[0,rows]
  ids=pkt[:,:4].contiguous().view(torch.int32).long();wt=pkt[:,4:8]
  st=view(h.state)[0,rows];lam=st[:,:3].double()
  hi=torch.where(wt!=0,ids,-1).amax(1)
  lo=torch.where((wt!=0)&(ids>=0),ids,99999).amin(1)
  group=torch.where(hi>=n+2562,1,torch.where(hi>=n,0,torch.where(hi//2601!=lo//2601,2,3)))
  valid=(ids>=0)&(ids<n)&(wt!=0)
  ix=(group[:,None]*n+ids)[valid]
  forces=torch.zeros((4*n,3),device='cuda',dtype=torch.double)
  forces.index_add_(0,ix,(lam[:,None]*wt[:,:,None])[valid])
  forces=forces.view(4,n,3)
  inc=torch.zeros(4*n,device='cuda',dtype=torch.double)
  inc.index_add_(0,ix,(lam.norm(dim=1)[:,None]*wt.abs())[valid])
  applied=forces.sum(0)-free.r[:n].double()
  if not pcg:torch.testing.assert_close(applied,op.rhs[:n].double(),atol=2e-4,rtol=1e-4)
  inert=(trial[:n]-inertia)*mass*90000
  return torch.cat([trial[:n],applied,inert,inert-free.r[:n],*forces,inc.view(4,n).T],dim=1).float().cpu().numpy()
 def reset(k):
  X=np.concatenate([saved[k-2],bodies[k-1]]);Y=np.concatenate([saved[k-3],bodies[k-2]])
  clip.state=X,(X-Y)*300,np.concatenate([x,bodies[k]])
  if pcg:view(o.pcg.history).zero_()
  probe.prepare(k)
  if not pcg:state.prepare([0],[0])
 watch=2141
 line=o.linesearch if pcg else state.search.line
 def record(k,j):
  v=snapshot()
  rows=view(h.rows)[0,:int(status[0,1])].long();rows=rows[rows>=0]
  pkt=view(o.assembly.contact_inputs)[0,rows]
  ids=pkt[:,:4].contiguous().view(torch.int32).long();wt=pkt[:,4:8]
  hi=torch.where(wt!=0,ids,-1).amax(1)
  mask=(hi<n+2562)&((ids==watch)&(wt!=0)).any(1)
  ix=rows[mask];st=view(h.state)[0,ix];dat=view(h.data)[0].T[ix]
  normal=st[:,4:7]
  y=(trial[ids[mask].clamp_min(0)]*wt[mask,:,None]).sum(1)
  g=(y*normal).sum(1)-dat[:,15];sl=y-dat[:,:3];sl=sl-normal*(sl*normal).sum(1)[:,None]
  c=view(o.contact.compliance).reshape(-1)[ix]
  lam=(st[:,:3]*normal).sum(1)
  q=I[Field.fb_inverse].view(torch.float32).item();width=I[Field.mesh_width].view(torch.float32).item()
  entries=torch.cat([ix[:,None],g[:,None],c[:,None],lam[:,None],sl.norm(dim=1)[:,None],normal,ids[mask],wt[mask],dat[:,15,None],st[:,:3],dat[:,:3]],1)
  alpha=view(line.stats)[0,0].item() if j else 0
  if not pcg:
   u=op.z[watch].cpu().numpy().copy() if j else np.zeros(3)
   rhs=state.force()[0,watch].cpu().numpy().copy()
  else:u=np.zeros(3);rhs=view(o.assembly.data.rhs).view(-1,3)[watch].cpu().numpy().copy()
  print(kind,k,j,'z um, Fz, rz, alpha, dz um, rhs z',*(round(float(t),6) for t in [v[watch,2]*1e6,v[watch,17],v[watch,5],alpha,u[2]*1e6,rhs[2]]),'rows',len(ix),flush=True)
  return dict(v=v,entry=entries.cpu().numpy(),u=u,rhs=rhs,alpha=alpha,q=q,width=width)
 for k in [605,805]:
  pause_if_requested(torch.cuda.synchronize)
  if k==605:
   reset(k);step();step()
   graph=torch.cuda.CUDAGraph()
   with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
   continue
  reset(k)
  for j in range(0,16):
   if j:graph.replay()
   if status[0,2].item() or diag.any().item() or (j and not pcg and not state.result[0].item()):print('invalid',k,j);break
   np.savez(f'ground/pair{kind}{j}.npz',**record(k,j))
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run(sys.argv[1])
