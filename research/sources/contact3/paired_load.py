from evaluate import *
from sphere import q,v,x,n,zup
from enjade import SimulationCfg
import csv
sys.path.append('../fb_tail')
import arena
bodies=zup(np.load('../long_fb/full.npz')['body'])
@torch.no_grad()
def main():
 cfg=SimulationCfg(dt=1/300,sweeps=1)
 cfg.solver.inner=8;cfg.solver.linesearch=True;cfg.solver.hybrid_dat_coordinates='auto'
 area=arena.Area()
 with area:probe=Probe(clip,300,p.margin,gap=p.gap,fb_width=p.fb_width,material=ShellMaterial(thickness=th,young=E,density=400.,bending_modulus=D),stiffness=p.stiffness,friction=p.friction,check_assembly=False,hybrid_dat='auto',cold_reseed=False,quadratic=True,solver_cfg=cfg)
 sim,w,o=probe.sim,probe.world,probe.owner
 line=o.linesearch;assert line is not None
 o.linesearch=None
 w.set_kinematics(q,v);w.set_targets(np.concatenate([x,bodies[1]]))
 view=torch.from_dlpack
 tar,status,diag=map(view,(w.target,o.integration.status,o.assembly.data.diagnostic))
 targets=torch.tensor(bodies,device='cuda')
 net=LearnedOptimizer().cuda().eval()
 net.load_state_dict(torch.load('../official_fb/train/weights_500000.pt',map_location='cpu',weights_only=True)['network'])
 state=fb.WorldBatch([AcceptedSample('sphere',p,{'frame':0},probe)],net,1);state.precondition=False
 be=state.backend;trial=be.trials[0];h=o.contact.history
 C=gpu.cudart
 regions=[(arena.chunks[0].address,(16<<30)-area.left)]+area.saved
 buf=[torch.empty(b,device='cuda',dtype=torch.uint8) for a,b in regions]
 def transfer(restore):
  for (addr,b),t in zip(regions,buf):
   dst,src=(addr,t.data_ptr()) if restore else (t.data_ptr(),addr)
   gpu._cuda(C.cudaMemcpyAsync,dst,src,b,C.cudaMemcpyKind.cudaMemcpyDeviceToDevice,torch.cuda.current_stream().cuda_stream)
 def start():
  h.previous.copy_(h.rows);o.begin_frame();be.evaluate_native(o,first=1)
 def step():state.step(False)
 def pcg():o.solve_outer();o.prepare_outer(0)
 def capture(fn):
  g=torch.cuda.CUDAGraph()
  with gpu._suspend_capture_gc(),torch.cuda.graph(g,stream=torch.cuda.current_stream()):fn()
  return g
 def dot(a,b):return (a*b).sum(-1)
 def measure(tag,j):
  rows=view(h.rows)[0,:status[0,1].item()].long();rows=rows[rows>=0].sort().values
  pkt=view(o.assembly.contact_inputs)[0,rows];st=view(h.state)[0,rows]
  ix=pkt[:,:4].contiguous().view(torch.int32).long();wt=pkt[:,4:8]
  hi=torch.where(wt!=0,ix,-1).amax(1)
  m=(hi>=n)&(hi<n+2562)&((ix>=0)&(ix<n)&(wt!=0)).any(1)
  rhs=(be.baseline_rhs[0][:n] if tag=='pcg' else state.force()[0])
  if j==0:
   nonlocal init
   snap=[trial.clone(),rows,st,pkt[:,8:11],rhs.clone()]
   if tag=='pcg':init=snap
   else:
    for i,(u,y) in enumerate(zip(init,snap)):
     if i<4:assert torch.equal(u,y),(k,i,(u-y).abs().max())
     else:assert (u-y).norm()<1e-5*u.norm(),(k,i,(u-y).norm(),u.norm())
  N=torch.nn.functional.normalize(st[m,4:7].double(),dim=1)
  f=pkt[m,8:11].double();lam=st[m,:3].double()
  def split(f):
   z=dot(f,N);return z.relu(),f-z[:,None]*N
  a,t=split(lam);b,s=split(f)
  ind=ix[m].clamp_min(0);w0=wt[m].double()
  X=trial[ind].double();d=view(h.data)[0].T[rows[m],:3].double()
  slip=split((w0[:,:,None]*X).sum(1)-d)[1].norm(dim=1)*300
  wc=w0*(ind<n);r=(X*wc[:,:,None]).sum(1)
  def torque(t):return (r[:,0]*t[:,1]-r[:,1]*t[:,0]).sum()
  def ang(X):return (rot*(X[:n].double()-ref)).sum()/den
  vals=[a.sum(),b.sum(),(a-b).abs().sum(),t.norm(dim=1).sum(),s.norm(dim=1).sum(),torque(t),torque(s),a@slip/a.sum(),b@slip/b.sum(),rhs.square().mean().sqrt(),ang(trial)]
  return torch.stack(vals)
 out=open('paired_load.csv','w',buffering=1);wr=csv.writer(out);wr.writerow('frame method iter incoming current mismatch dual_ft assembled_ft dual_torque assembled_torque slip_in slip_now rms angle'.split())
 init=None
 for k in range(1,1201):
  pause_if_requested(torch.cuda.synchronize)
  tar[n:].copy_(targets[k]);status[:,2:].zero_()
  test=k>600 and k%5==0
  if k==1:
   start();step();step();gs=capture(start);gf=capture(step);gc=capture(o.commit_frame)
  else:gs.replay()
  if test:
   transfer(False);o.linesearch=line
   for arr,clean in probe.assembly_scratch:arr.copy_(clean)
   h.order_rank.fill_(-1);h.control[0,3:4].fill_(1)
   for f in o.assembly.refresh:f()
   o.pcg.initialize();o.assembly()
   ref=trial[:n].double().clone();rot=torch.stack([-ref[:,1],ref[:,0],torch.zeros_like(ref[:,0])],1);den=rot.square().sum()
   pc=[measure('pcg',0)]
   for j in range(1,16):
    if k==605 and j<=2:
     pcg()
     if j==2:gpc=capture(pcg)
    else:gpc.replay()
    pc.append(measure('pcg',j))
   assert not status[0,2].item() and not diag.any().item()
   transfer(True);o.linesearch=None
  if test:nn=[measure('fb',0)]
  for j in range(3 if k==1 else 1,16):
   gf.replay()
   if test:nn.append(measure('fb',j))
  if test:
   for tag,vals in [('pcg',pc),('fb',nn)]:
    for j,row in enumerate(torch.stack(vals).tolist()):wr.writerow([k,tag,j,*row])
   if k%50==0 or k==605:print(k,pc[1].tolist(),nn[1].tolist(),flush=True)
  gc.replay()
  assert not status[0,2].item() and not diag.any().item() and state.result[0].item(),k
  if k%200==0:print('frame',k,flush=True)
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):main()
