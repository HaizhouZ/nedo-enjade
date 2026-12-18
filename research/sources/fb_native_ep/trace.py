from sphere_run import *
import arena,csv
from slip_diag import Meter
@torch.no_grad()
def run(src):
 cfg=SimulationCfg(dt=1/300,sweeps=1)
 cfg.solver.inner=8;cfg.solver.linesearch=True;cfg.solver.hybrid_dat_coordinates='auto'
 area=arena.Area()
 with area:probe=Probe(clip,300,p.margin,gap=p.gap,fb_width=p.fb_width,material=ShellMaterial(thickness=th,young=E,density=400.,bending_modulus=D),stiffness=p.stiffness,friction=p.friction,check_assembly=False,hybrid_dat='auto',cold_reseed=True,quadratic=True,solver_cfg=cfg)
 w,o=probe.world,probe.owner
 seed=np.load(out/'settled.npz')
 w.set_kinematics(seed['q'],seed['v']);w.set_targets(np.concatenate([x,bodies[601]]))
 view=torch.from_dlpack
 tar,status,diag=map(view,(w.target,o.integration.status,o.assembly.data.diagnostic))
 targets=torch.tensor(bodies,device='cuda')
 line=o.linesearch;o.linesearch=None
 net=LearnedOptimizer().cuda().eval()
 weights={a:torch.load(f'{a}/weights_006000.pt',map_location='cuda',weights_only=True)['network'] for a in ['native','literal','projected']}
 def select(a,b):
  net.load_state_dict({k:weights[b if k.startswith("scale_head.") else a][k] for k in weights[a]})
 select(src,src)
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
 persistent=[torch.empty_like(x) for x in buf+spare]
 def start():
  h.previous.copy_(h.rows);o.begin_frame();be.evaluate_native(o,first=1)
 def step():state.step(False)
 def capture(fn):
  g=torch.cuda.CUDAGraph()
  with gpu._suspend_capture_gc(),torch.cuda.graph(g,stream=torch.cuda.current_stream()):fn()
  return g
 inds=W=normals=K=initF=None
 from enjade.common.fields import Field
 I=view(o.integration.integers)[0].view(torch.float32)
 inv,width=I[Field.fb_inverse].item(),I[Field.mesh_width].item()
 print('inv width',inv,width,flush=True)
 def contact():
  rows=view(h.rows)[0,:status[0,1].item()].long();rows=rows[rows>=0]
  pkt=view(o.assembly.contact_inputs)[0,rows]
  ix=pkt[:,:4].contiguous().view(torch.int32).long();wt=pkt[:,4:8]
  hi=torch.where(wt!=0,ix,-1).amax(1)
  m=(hi>=n)&(hi<n+2562)&((ix>=0)&(ix<n)&(wt!=0)).any(1)
  rows=rows[m];st=view(h.state)[0,rows];D=view(h.data)[0].T[rows]
  return dict(rows=rows,keys=view(h.keys)[0].T[rows],st=st,pkt=pkt[m],data=D,c=view(o.contact.compliance).reshape(-1)[rows],ct=view(o.contact.tangent_compliance).reshape(-1,2)[rows],X=be.trials[0].clone())
 frozen=int(view(o.integration.integers)[0,Field.freeze_friction_recovery])
 print('frozen recovery',frozen,flush=True)
 pkt=view(o.assembly.contact_inputs)[0]
 recovered=torch.empty_like(pkt[:,17:20],memory_format=torch.contiguous_format)
 disp=torch.empty_like(be.solver_steps[0])
 original=o.finish_outer
 def tapped(*args):
  original(*args)
  with torch.cuda.stream(torch.cuda.ExternalStream(gpu.current_stream().cuda_stream)):
   recovered.copy_(pkt[:,17:20]);disp.copy_(be.solver_steps[0])
 o.finish_outer=tapped
 def assemble():
  for arr,clean in probe.assembly_scratch:arr.copy_(clean)
  h.order_rank.fill_(-1);h.control[0,3:4].fill_(1)
  for f in o.assembly.refresh:f()
  o.pcg.initialize();o.assembly()
 def pcg():o.solve_outer();o.prepare_outer(0)
 def alt():
  assemble();o._reset_predictor(False);o.pcg.solve();line()
 def cpu(p):return {k:v.cpu() for k,v in p.items()}
 saved=np.load('rollout/PCG5x8_settled.npz')['q']
 for k in (905,605,755,1055,1195):
  pause_if_requested(torch.cuda.synchronize)
  X=np.concatenate([saved[k-2],bodies[k-1]]);Y=np.concatenate([saved[k-3],bodies[k-2]])
  clip.state=X,(X-Y)*300,np.concatenate([x,bodies[k]])
  def reset():
   o.linesearch=None;probe.prepare(k);state.prepare([0],[0])
  reset()
  if k==905:
   step();step();gf=capture(step);reset()
  transfer(False)
  torch._foreach_copy_(persistent,buf+spare)
  for method in ('pcg','native','literal'):
   torch._foreach_copy_(buf+spare,persistent)
   transfer(True)
   if method=='pcg':
    o.linesearch=line;assemble()
   else:
    o.linesearch=None;select(method,method)
   data=[cpu(contact())]
   if method=='pcg':initial=data[0]
   else:
    for key in ['keys','X','st']:torch.testing.assert_close(data[0][key],initial[key],rtol=1e-5,atol=1.e-7)
   for j in range(1,16):
    pause_if_requested(torch.cuda.synchronize)
    p0=data[-1];idx=p0['rows'].cuda()
    if method=='pcg':
     if k==905 and j<=2:
      pcg()
      if j==2:gpc=capture(pcg)
     else:gpc.replay()
     p0['alpha']=float(view(line.stats).flatten()[0])
    else:
     transfer(False)
     if k==905 and method=='native' and j<=2:
      alt()
      if j==2:ga=capture(alt)
     else:ga.replay()
     assert not status[0,2].item() and not diag.any().item()
     p0['alt']=be.solver_steps[0].cpu()
     p0['alpha']=float(view(line.stats).flatten()[0])
     p0['assembly_err']=float((pkt[idx,8:17]-p0['pkt'][:,8:17].cuda()).norm()/pkt[idx,8:17].norm().clamp_min(1e-20))
     transfer(True);gf.replay()
    assert not status[0,2].item() and not diag.any().item() and (method=='pcg' or state.result[0].item())
    p0['dx']=disp.cpu();p0['rec']=recovered[idx].cpu()
    data.append(cpu(contact()))
   torch.save((frozen,data),f'recovery_trace/{k}_{method}.pt')
   print(k,method,len(data[0]['rows']),flush=True)
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run('native')
