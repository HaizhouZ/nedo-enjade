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
  from direction_ls2 import NativeSearch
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
 ls=state.search
 old=ls.__class__.__call__
 from training.enjade_matrix import apply_cloth_matrix_views
 hist=view(o.pcg.history)
 def inspect(self,full):
  self.bnet=state.force()[0].clone()
  self.raw=full[0].clone()
  self.pos=trial.clone()
  self.rc=status[0,1].clone()
  self.rows=view(h.rows)[0].clone()
  self.st=view(h.state)[0].clone()
  self.offset=view(h.data)[0,15].clone()
  return old(self,full)
 ls.__class__.__call__=inspect
 import csv
 from nedo.nn.network import node_features,free_rms,MIN_LOG_SCALE
 f=open('features/steps.csv','w',buffering=1);wr=csv.writer(f)
 wr.writerow('frame outer case dz_mm pair_mm remaining2 q ratio check'.split())
 fw=open('features/signals.csv','w',buffering=1);ww=csv.writer(fw)
 ww.writerow('frame outer rms gz prev_gz u prev_u feat prev_feat hist_dz scaled_hist_dz doubled_feat global_n sat_n sat_power power sat_prev_n active_n active_sat_n active_both_n active_flat_n active_flat_power active_power hard_n hard_sat_n hard2 hard_sat2 remaining2 remaining_sat2'.split())
 def step():
  h0=state.hist.clone()
  state.step(False)
  cur=-ls.bnet[None]
  ft,raw=node_features(gradient=cur,history=h0,pinned=state.mask)
  rms=free_rms(raw,state.mask)
  u=cur/rms;v=h0.last_gradient/rms
  def forward(t):
   z,vec=net.encode(t[0],state.graph)
   ctrl=net.scale_controller(z.mean(dim=0,keepdim=True))
   return (h0.log_scale[0]+ctrl).clamp_min(MIN_LOG_SCALE).exp()*vec
  def combine(x,y):return torch.cat([x,y,ft[:,:,6:]],2)
  def widen(x):return 30*torch.tanh(x/30.)
  bumped=cur.clone();bumped[0,2141,2]*=2
  bt,_=node_features(gradient=bumped,history=h0,pinned=state.mask)
  lock=ft.clone();lock[0,2141,2]=10*torch.tanh(u[0,2141,2]*.2)
  x0,y0=ft[:,:,:3],ft[:,:,3:6]
  variants={'base':forward(ft),'current30':forward(combine(widen(u),y0)),'prev30':forward(combine(x0,widen(v))),'both30':forward(combine(widen(u),widen(v))),'unclip':forward(combine(u,v)),'twice':forward(bt),'twice_fixed_rms':forward(lock),'pcg':ls.lsp[:n]}
  rows=ls.rows.long();valid=(torch.arange(len(rows),device='cuda')<ls.rc)&(rows>=0);rows=rows.clamp_min(0)
  z=ls.orig[0,rows];ids=z[:,:4].contiguous().view(torch.int32).long()
  w=z[:,4:8];no=ls.st[rows,4:7];idx=ids.clamp(0,len(trial)-1)
  def normal(y):return ((y[idx]*w[:,:,None]).sum(1)*no).sum(1)
  gap=normal(ls.pos)-ls.offset[rows]
  hard=(-gap-.0001).relu();mask=valid&(hard>1e-5)
  watch=(ids[:,0]==1937)&(ids[:,1]==2140)&(ids[:,2]==2141)&(ids[:,3]==2192)&valid
  b=ls.lsp[:n];rhs=ls.rhs[:n];en=(ls.diag==0).all().int().view(1)
  def q(y):return (y[:n]*(rhs-.5*apply_cloth_matrix_views(ls.views,y,en)[:n])).sum()
  pad=lambda t:torch.nn.functional.pad(t,(0,0,0,len(trial)-n))
  vals=[]
  for name,t in variants.items():
   y=pad(t);dx=normal(y)
   vals.append(torch.stack([t[2141,2]*1000,torch.where(watch,dx,0.).sum()*1000,torch.where(mask,(hard-dx).relu()**2,0.).sum(),q(y),t.norm()/b.norm().clamp_min(1e-25),(variants['base']-ls.raw[:n]).abs().max()]))
  ls.vals=torch.stack(vals);ls.names=list(variants)
  sat=x0[0].abs()>=9.9;prev=y0[0].abs()>=9.9
  active=torch.zeros_like(trial[:,0]).index_add_(0,idx.flatten(),(mask[:,None]*w.abs()).flatten())[:n]>0
  free=(ids>=0)&(ids<n)&(w.abs()>1e-5)
  hit=(sat.any(1)[ids.clamp(0,n-1)]&free).any(1)&mask
  flat=active[:,None]&sat&prev&(x0[0]*y0[0]>0)
  power=cur[0]**2
  rem=(hard-normal(ls.raw)).relu()**2
  pick=lambda a:a[0,2141,2]
  ls.signals=torch.stack([rms.squeeze(),pick(cur),pick(h0.last_gradient),pick(u),pick(v),pick(x0),pick(y0),pick(h0.last_update)*1000,pick(ft[:,:,6:]),pick(bt),torch.ones_like(power).sum(),sat.sum(),(sat*power).sum(),power.sum(),prev.sum(),active.sum(),(active&sat.any(1)).sum(),(active[:,None]&sat&prev).sum(),flat.sum(),(power*flat).sum(),(power*active[:,None]).sum(),mask.sum(),hit.sum(),torch.where(mask,hard**2,0.).sum(),torch.where(hit,hard**2,0.).sum(),torch.where(mask,rem,0.).sum(),torch.where(hit,rem,0.).sum()])
 def report(k,j):
  ww.writerow([k,j,*ls.signals.tolist()])
  for name,v in zip(ls.names,ls.vals.tolist()):wr.writerow([k,j,name,*v])
 for k in [805]+[i for i in range(605,1196,10) if i!=805]:
  pause_if_requested(torch.cuda.synchronize)
  if k==805:
   reset(605);step();step()
   graph=torch.cuda.CUDAGraph()
   with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
  reset(k)
  for j in range(1,16):
   graph.replay()
   assert not status[0,2].item() and not diag.any().item() and state.result[0].item()
   report(k,j)
  print(k,flush=True)
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run(sys.argv[1])
