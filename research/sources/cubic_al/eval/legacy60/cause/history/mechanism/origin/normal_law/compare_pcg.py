from evaluate import *
from sphere import z,q,v,x,n,zup,body
from enjade import SimulationCfg
out=Path('rollout')
zz=np.load('../long_fb/full.npz')
for key in ['x','b','f']: assert np.array_equal(z[key],zz[key])
bodies=zup(zz['body'])
import csv,os,arena
from bulk_energy import ClothBulkEnergy
dest=Path(__file__).resolve().parent
@torch.no_grad()
def run(tag):
 pcg=False
 inner=int(tag) if pcg else 50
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

 from training.enjade_matrix import _compiled,cloth_matrix_views
 views=cloth_matrix_views(o.pcg.assembly)
 rows0,meta0,coeff0,inv0=views
 enabled=torch.ones(1,device="cuda",dtype=torch.int32)
 def apply_cloth_matrix(assembly,d):
  vector=torch.zeros_like(trial); vector[:n].copy_(d)
  output=torch.empty_like(d)
  _compiled(d.device,meta0.shape[1],inv0.shape[1])(rows0,meta0,coeff0,inv0,vector.flatten(),output.flatten(),enabled,3*n)
  return output
 def metrics(b,d):
  y=apply_cloth_matrix(o.pcg.assembly,d).double()
  b=b.double();d=d.double()
  num=(d*b).sum()
  curv=(d*y).sum()
  ratio=curv/num
  rem=(b-y).norm()/b.norm()
  return torch.stack([num,curv,ratio,rem,num-curv*.5,d.norm()/n**.5*1.e6, ((y-b)[:,2]*d[:,2]).sum(), (b[:,2]*d[:,2]).sum()]),b-y
 def native_solve():
  for arr,clean in probe.assembly_scratch:arr.copy_(clean)
  h.order_rank.fill_(-1);h.control[0,3:4].fill_(1)
  for f in o.assembly.refresh:f()
  o.pcg.initialize()
  o.assembly()
  o._reset_predictor(False)
  o.pcg.solve()
 def advance():
  o.finish_outer()
  state.backend.evaluate_native(o,first=0)
 def record(k,j):
  start=trial.clone();r=rhs.clone();before=actual()
  dn,_=net(gradient=-state.force(),history=state.hist,pinned=state.mask,graph=state.graph)
  dn=dn[0].clone()
  transfer(False)
  native_solve()
  assert not diag.any().item() and not status[0,2].item()
  b=state.backend.baseline_rhs[0][:n].clone()
  mismatch=(b-r).norm()/r.norm()
  assert mismatch<1.e-4,mismatch
  dp=view(o.pcg.soft_result).reshape(-1,3)[:n].clone()
  if k==605 and j==3:
   col=meta0[:int(rows0[4*n]),0]
   print(n,len(trial),col.min().item(),col.max().item(),int((col>=n).sum()),flush=True)
  pc,res=metrics(b,dp)
  nn,_=metrics(b,dn)
  assert torch.isfinite(nn).all(),(k,j,nn)
  pcgres=view(o.pcg.workspace.residual).reshape(-1,3)[:n]
  check=(res-pcgres).norm()/b.norm()
  assert check<0.005,(check,pc,res.norm(),pcgres.norm())
  def row(tag,d,t):
   assert not diag.any().item() and not status[0,2].item(),(k,j,tag)
   f=actual()
   p=(-rhs.double()*d.double()).sum(0)
   dd=(trial[:n]-start[:n]).double()
   return [k,j,tag,float(mismatch),float(check),*t.tolist(),float(p.sum()),float(p[2]),float(rms(r)),float(rms(rhs)),float(rms(before)),float(rms(f)),float((dd-d).norm()/d.norm())]
  # Fork before native nonlinear transition, measuring line-searched and unscaled variants.
  line()
  dq=view(o.pcg.soft_result).reshape(-1,3)[:n].clone()
  alpha=(dp.double()*dq).sum()/dp.double().square().sum()
  assert (dq-alpha*dp).norm()<1e-5*dp.norm()
  bd,cv=pc[0]*alpha,pc[1]*alpha**2
  qt=torch.stack([bd,cv,pc[2]*alpha,((1-alpha)*b.double()+alpha*res).norm()/b.double().norm(),bd-.5*cv,pc[5]*alpha,alpha**2*(pc[6]+pc[7])-alpha*pc[7],pc[7]*alpha])
  advance()
  line_row=row('pcg_line',dq,qt)
  transfer(True)
  native_solve()
  dp2=view(o.pcg.soft_result).reshape(-1,3)[:n].clone()
  pc2,_=metrics(b,dp2)
  assert torch.isfinite(pc2).all()
  assert (dp2-dp).norm() < 1.e-3*dp.norm()
  dp=dp2;pc=pc2
  advance()
  a=row('pcg50',dp,pc)
  transfer(True)
  assert torch.equal(start,trial) and torch.equal(r,rhs)
  graph.replay()
  assert state.result[0].item()
  b=row('nedo',dn,nn)
  return [a,b,line_row]
 with open(dest/'paired_pcg.csv','w',buffering=1) as f:
  wr=csv.writer(f)
  wr.writerow('frame j method rhsErr matErr bTd dTAd ratio rem drop dxum qPostZ bZdZ post postZ preRHS postRHS preR postR dxErr'.split())
  for k in range(605,1200,10):
   reset(k)
   np.testing.assert_allclose(trial[:n].cpu().numpy(),old['initial'][(k-605)//10],rtol=0,atol=2e-7)
   for j in range(1,16):
    if j in [3,5,10,15]:wr.writerows(record(k,j))
    else:graph.replay()
   if k%100==5:print(k,flush=True)
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run(sys.argv[1])
