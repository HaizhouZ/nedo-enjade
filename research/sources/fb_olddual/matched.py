from sphere_run import *
import arena,csv
from slip_diag import Meter
@torch.no_grad()
def run(src):
 cfg=SimulationCfg(dt=1/300,sweeps=1)
 cfg.solver.inner=8;cfg.solver.linesearch=False;cfg.solver.hybrid_dat_coordinates='auto'
 area=arena.Area()
 with area:probe=Probe(clip,300,p.margin,gap=p.gap,fb_width=p.fb_width,material=ShellMaterial(thickness=th,young=E,density=400.,bending_modulus=D),stiffness=p.stiffness,friction=p.friction,check_assembly=False,hybrid_dat='auto',cold_reseed=True,quadratic=False,solver_cfg=cfg)
 w,o=probe.world,probe.owner
 seed=np.load(out/'settled.npz')
 w.set_kinematics(seed['q'],seed['v']);w.set_targets(np.concatenate([x,bodies[601]]))
 view=torch.from_dlpack
 tar,status,diag=map(view,(w.target,o.integration.status,o.assembly.data.diagnostic))
 targets=torch.tensor(bodies,device='cuda')
 meter=Meter(o,1,15)
 net=LearnedOptimizer().cuda().eval()
 weights={a:torch.load(f'train/weights_{a}000.pt',map_location='cuda',weights_only=True)['network'] for a in [160,300]}
 def select(a,b):
  net.load_state_dict({k:weights[b if k.startswith("scale_head.") else a][k] for k in weights[a]})
 select(300,300) if src==500 else select(src,src)
 state=fb.WorldBatch([AcceptedSample('sphere',p,{'frame':0},probe)],net,1)
 be=state.backend;h=o.contact.history
 regions=[(arena.chunks[0].address,(16<<30)-area.left)]+area.saved
 buf=[torch.empty(b,device='cuda',dtype=torch.uint8) for a,b in regions]
 ext=[state.hist.last_gradient,state.hist.last_update,state.hist.log_scale,*state.rhs]
 spare=[torch.empty_like(t) for t in ext]
 def transfer(restore):
  C=gpu.cudart
  for (addr,b),t in zip(regions,buf):
   dst,s=(addr,t.data_ptr()) if restore else (t.data_ptr(),addr)
   gpu._cuda(C.cudaMemcpyAsync,dst,s,b,C.cudaMemcpyKind.cudaMemcpyDeviceToDevice,torch.cuda.current_stream().cuda_stream)
  for a,b in zip(ext,spare):(a if restore else b).copy_(b if restore else a)
 def start():
  h.previous.copy_(h.rows);o.begin_frame();be.evaluate_native(o,first=1)
 def step():state.step(False)
 def capture(fn):
  g=torch.cuda.CUDAGraph()
  with gpu._suspend_capture_gc(),torch.cuda.graph(g,stream=torch.cuda.current_stream()):fn()
  return g
 inds=W=normals=K=initF=None
 def initial():
  rows=view(h.rows)[0,:status[0,1].item()].long();rows=rows[rows>=0]
  pkt=view(o.assembly.contact_inputs)[0,rows];st=view(h.state)[0,rows]
  ix=pkt[:,:4].contiguous().view(torch.int32).long();wt=pkt[:,4:8]
  hi=torch.where(wt!=0,ix,-1).amax(1)
  m=(hi>=n)&(hi<n+2562)&((ix>=0)&(ix<n)&(wt!=0)).any(1)
  nonlocal inds,W,normals,K,initF
  inds=ix[m].clamp(0,n-1);W=wt[m]*((ix[m]>=0)&(ix[m]<n))
  normals=st[m,4:7];K=pkt[m,11:17][:,[[0,1,2],[1,3,4],[2,4,5]]]
  initF=pkt[m,8:11]
  N=st[m,4:7];lam=(st[m,:3]*N).sum(1).relu();F=(pkt[m,8:11]*N).sum(1)
  return [t.clone() for t in [be.trials[0],rows,st,pkt.view(torch.int32),*ext]],torch.stack([lam.sum(),F.relu().sum(),(lam>1e-8).sum(),state.force().square().mean().sqrt(),state.hist.log_scale.exp().mean()])
 def effect():
  dx=state.hist.last_update[0]
  d=(dx[inds]*W[:,:,None]).sum(1)
  kd=(K@d[:,:,None]).squeeze(2)
  fn=(normals*initF).sum(1)
  predicted=(normals*(initF-kd)).sum(1).relu()
  return torch.stack([predicted.sum(),(predicted-fn.relu()).relu().sum(),(fn.relu()-predicted).relu().sum(),(normals*d).sum(1).mean()*1e6])
 def stat():
  dx=state.hist.last_update
  return torch.stack([dx.square().mean().sqrt(),state.hist.log_scale.exp().mean(),state.result[2],state.result[0]])
 f=open(f'matched/{sys.argv[1]}.csv','w',buffering=1);wr=csv.writer(f);wr.writerow('src frame body head j incoming projected active rms0 scale0 dx scale rms valid count load ft slip predicted added removed dn_um'.split())
 if src==500:src=300;select(src,src)
 other=460-src
 d=np.load(f'rollout/fb{src}000_settled.npz' if sys.argv[1]!='500' else 'rollout/PCG5x8_settled.npz')
 saved=d['q']
 for k in range(605,1201,10):
   pause_if_requested(torch.cuda.synchronize)
   X=np.concatenate([saved[k-2],bodies[k-1]]);Y=np.concatenate([saved[k-3],bodies[k-2]])
   clip.state=X,(X-Y)*300,np.concatenate([x,bodies[k]])
   def reset():
    probe.prepare(k);state.prepare([0],[0]);meter.i.zero_();meter.data.zero_()
   reset()
   if k==605:
    step();step();gf=capture(step);reset()
   transfer(False);snap,info=initial()
   for a,b in [(other,other),(src,other),(other,src),(src,src)]:
    transfer(True);meter.i.zero_();meter.data.zero_();select(a,b)
    check,_=initial()
    for i,(u,vv) in enumerate(zip(snap,check)):assert torch.equal(u,vv),(k,i)
    stats=[]
    for j in range(15):
     gf.replay();stats.append(stat())
     if j==0: eff=effect()
    assert meter.i.item()==15 and not status[0,2].item() and not diag.any().item()
    vals=meter.data[0,:,0]
    result=torch.cat([torch.stack(stats),vals[:,:3],vals[:,5:6]/vals[:,1:2].clamp_min(1e-15)],1).tolist()
    extra=eff.tolist();ii=info.tolist()
    for j,row in enumerate(result):wr.writerow([int(sys.argv[1]),k,a,b,j+1,*ii,*row,*extra])
   if k%100==5:print(src,k,info.tolist(),flush=True)
 f.close()
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run(int(sys.argv[1]))
