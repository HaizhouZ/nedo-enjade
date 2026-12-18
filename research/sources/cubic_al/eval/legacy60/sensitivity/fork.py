from sphere_run import *
import csv,os,arena
from bulk_energy import ClothBulkEnergy
dest=Path(__file__).resolve().parent
@torch.no_grad()
def run(tag):
 pcg=tag!='fb500'
 inner=int(tag) if pcg else 100
 cfg=SimulationCfg(dt=1/300,sweeps=1)
 cfg.solver.inner=inner;cfg.solver.linesearch=True;cfg.solver.hybrid_dat_coordinates='auto'
 area=arena.Area()
 with area:probe=Probe(clip,300,p.margin,gap=p.gap,fb_width=p.fb_width,material=ShellMaterial(thickness=th,young=E,density=400.,bending_modulus=D),stiffness=p.stiffness,friction=p.friction,check_assembly=pcg,hybrid_dat='auto',cold_reseed=True,quadratic=True,solver_cfg=cfg)
 w,o=probe.world,probe.owner
 line=o.linesearch;assert line is not None
 o.linesearch=None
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
  state.use_secant=False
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
 I=view(o.integration.integers)[0]
 assert I[Field.contact_area_enabled].item()==0 and abs(I[Field.fb_inverse].view(torch.float32).item()-.01)<1e-6 and abs(I[Field.mesh_width].view(torch.float32).item()-1e-4)<1e-9
 pack=view(o.assembly.contact_inputs)[0]
 def rms(x):return x.double().norm()*1000/(n**.5)
 def packet():
  rows=view(h.rows)[0,:int(status[0,1])].long();rows=rows[rows>=0]
  pkt=pack[rows]
  ids=pkt[:,:4].contiguous().view(torch.int32).long();wt=pkt[:,4:8]
  st=view(h.state)[0,rows];norm=st[:,4:7].double()
  data=view(h.data)[0].T[rows]
  y=(trial[ids.clamp_min(0)]*wt[:,:,None]).sum(1)
  dep=data[:,15]-(y*norm.float()).sum(1)
  lam=(st[:,:3].double()*norm).sum(1).clamp_min(0.)
  c=view(o.contact.compliance).reshape(-1)[rows].double()
  H=pkt[:,11:17][:,[0,1,2,1,3,4,2,4,5]].double().view(-1,3,3)
  kn=((H@norm[...,None]).squeeze(-1)*norm).sum(1)
  keys=view(h.keys)[0,:2].T[rows].long()
  key=keys[:,0]*(2**32)+(keys[:,1]%(2**32))
  assert len(key.unique())==len(key)
  return rows,key,kn,lam,c,(c*lam*.01).clamp_max(.0001)-dep,norm,st[:,7],ids,wt
 def actual():
  free.force_only()
  rows=view(h.rows)[0,:int(status[0,1])].long();rows=rows[rows>=0]
  pkt=pack[rows]
  ids=pkt[:,:4].contiguous().view(torch.int32).long();wt=pkt[:,4:8].double()
  lam=view(h.state)[0,rows,:3].double()
  m=(ids>=0)&(ids<n)&(wt!=0)
  r=-free.r[:n].double()
  r.index_add_(0,ids[m],(wt[:,:,None]*lam[:,None])[m])
  return r
 reset(605);step();step()
 graph=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
 regions=[(arena.chunks[0].address,(16<<30)-area.left)]+area.saved
 buf=[torch.empty(b,device='cuda',dtype=torch.uint8) for a,b in regions]
 extra=[state.hist.last_gradient,state.hist.last_update,state.hist.log_scale,*state.rhs,*state.backend.enabled]
 copies=[torch.empty_like(x) for x in extra]
 def transfer(restore):
  C=gpu.cudart
  for (addr,b),t in zip(regions,buf):
   dst,src=(addr,t.data_ptr()) if restore else (t.data_ptr(),addr)
   gpu._cuda(C.cudaMemcpyAsync,dst,src,b,C.cudaMemcpyKind.cudaMemcpyDeviceToDevice,torch.cuda.current_stream().cuda_stream)
  for v,s in zip(extra,copies):(v if restore else s).copy_(s if restore else v)
 def pcg_step():
  o.solve_outer();o.prepare_outer(0)
 def fork(k,j,prev,wr):
  nonlocal pg
  rows,key,K,L,C,G,N,E,ids,wt=packet()
  ss,ix=torch.sort(prev[1]);at=torch.searchsorted(ss,key).clamp_max(len(ss)-1);i=ix[at]
  same=(ss[at]==key)&((N*prev[6][i]).sum(1)>.99)
  P=prev[2][i];Lu=prev[3][i];Cu=prev[4][i];Gu=prev[5][i]
  match=same&(P>1e-4)&(K>1e-4)
  def sensitive(l,c,g):return (l>1e-6)&(l<=.001)&(g.abs()<=.1*l*c)
  light=match&(sensitive(L,C,G)|sensitive(Lu,Cu,Gu))
  wide=match&((((L>1e-6)&(L<=.005))&(G.abs()<=.2*C*L))|(((Lu>1e-6)&(Lu<=.005))&(Gu.abs()<=.2*Cu*Lu)))
  r0=actual();start=trial.clone();orig=pack[rows,:17].clone();r=rhs.clone()
  transfer(False);o.linesearch=line
  for name,mask in [('fresh',torch.zeros_like(light)),('light',light),('wide',wide),('rest',match&~wide),('all',match),('repeat',torch.zeros_like(light))]:
   transfer(True)
   for arr,clean in probe.assembly_scratch:arr.copy_(clean)
   h.order_rank.fill_(-1);h.control[0,3:4].fill_(1)
   for f in o.assembly.refresh:f()
   o.pcg.initialize()
   assert torch.equal(trial,start) and torch.equal(pack[rows,8:17],orig[:,8:17])
   if mask.any():
    t=N[mask]
    delta=(P[mask]-K[mask])[:,None]*t[:,[0,0,0,1,1,2]]*t[:,[0,1,2,1,2,2]]
    pack[rows[mask],11:17]+=(delta/(t.square().sum(1)[:,None]**2)).float()
   o.assembly()
   pack[rows,11:17]=orig[:,11:17]
   rel=(state.backend.baseline_rhs[0][:n]-r).norm()/r.norm()
   assert rel<1e-4,rel
   if pg is None:
    pcg_step()
    pg=torch.cuda.CUDAGraph()
    with gpu._suspend_capture_gc(),torch.cuda.graph(pg,stream=torch.cuda.current_stream()):pcg_step()
   else:pg.replay()
   assert not diag.any().item() and not status[0,2].item(),(name,k,j)
   post=actual()
   if name=='fresh':ref=trial.clone()
   wr.writerow([k,j,name,len(rows),match.sum().item(),mask.sum().item(),float(rel),float(rms(r0)),float(rms(post)),float(rms(trial[:n]-ref[:n])*1e3),float(rms(trial[:n]-start[:n])*1e3)])
  transfer(True);o.linesearch=None
  assert torch.equal(start,trial) and torch.equal(r,rhs)
  graph.replay()
  assert state.result[0].item() and not diag.any().item() and not status[0,2].item()
  wr.writerow([k,j,'nedo',len(rows),match.sum().item(),0,0,float(rms(r0)),float(rms(actual())),float(rms(trial[:n]-ref[:n])*1e3),float(rms(trial[:n]-start[:n])*1e3)])
 pg=None
 with open(dest/(os.getenv('OUT','fork')+'.csv'),'w',buffering=1) as f:
  wr=csv.writer(f);wr.writerow('frame j mode total matched changed rhs_err R0 R diff_um step_um'.split())
  for k in range(605,int(os.environ.get('END','1200')),10):
   reset(k)
   np.testing.assert_allclose(trial[:n].cpu().numpy(),old['initial'][(k-605)//10],rtol=0,atol=2e-7)
   for j in range(1,16):
    if j in [4,9,14]:prev=packet()
    if j in [5,10,15]:fork(k,j,prev,wr)
    else:graph.replay()
   if k%100==5:print(k,flush=True)
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run(sys.argv[1])
