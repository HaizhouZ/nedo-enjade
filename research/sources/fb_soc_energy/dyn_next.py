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
 pcg=kind.startswith('pcg')
 cfg=SimulationCfg(dt=1/300,sweeps=1)
 cfg.solver.inner=100 if kind=='pcg100' else 8;cfg.solver.linesearch=True;cfg.solver.hybrid_dat_coordinates='auto'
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
 from native_ls import NativeSearch
 if kind=='linear':
  import linear_input
  linear_input.activate()
 net=LearnedOptimizer().cuda().eval()
 folder='linear500k' if kind=='linear' else 'train'
 net.load_state_dict(torch.load(folder+'/weights_500000.pt',map_location='cpu',weights_only=True)['network'])
 recovery=o.contact_recovery.calls
 assert len(recovery)==1
 state=fb.WorldBatch([AcceptedSample('sphere',p,{'frame':0},probe)],net,1)
 state.search=NativeSearch(o,probe)
 op=state.local.contacts[o]
 assert op.p==0
 freeze=int(I[Field.freeze_friction_recovery])
 area_enabled=int(I[Field.contact_area_enabled])
 print('flags',freeze,area_enabled)
 inverse=I[Field.fb_inverse].view(torch.float32).item()
 width=I[Field.mesh_width].view(torch.float32).item()
 packet=view(o.assembly.contact_inputs)[0]
 predictor=view(o.contact.predictor)
 before={}
 original=state.local.recover
 def capture_native(full):
  before['packet']=packet.clone()
  before['state']=view(h.state)[0].clone()
  before['predata']=view(h.data)[0].T.clone()
  before['pre_c']=view(o.contact.compliance).reshape(-1).clone()
  before['mu']=view(h.data)[0,12].clone()
  backup=predictor.clone()
  recovery[0]()
  before['native']=packet[:,17:20].clone()
  predictor.copy_(backup)
  packet.copy_(before['packet'])
  original(full)
 state.local.recover=capture_native
 def step():
  inputs=[t.clone() for t in (state.force(),state.hist.last_gradient,state.hist.last_update,state.hist.log_scale,trial)]
  state.step(False)
  _,grad,_,_,_,res=state.local.score(state,state.force())
  return grad[0],res[0],inputs
 def reset(k):
  X=np.concatenate([saved[k-2],bodies[k-1]])
  Y=np.concatenate([saved[k-3],bodies[k-2]])
  clip.state=X,(X-Y)*300,np.concatenate([x,bodies[k]])
  probe.prepare(k)
  state.prepare([0],[0])
 reset(605)
 step()
 step()
 graph=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
  grad,res,inputs=step()
 refs=np.load('segmented/pcg100.npy')
 out=Path('segmented/dyn_step')
 out.mkdir(exist_ok=True)
 plan=o.assembly.local.plan
 elements=view(plan.elements).cpu().numpy()
 print(elements.shape, elements.dtype,plan.tri_count,flush=True)
 np.savez(out/'elements.npz',elements=elements,count=plan.tri_count)
 for k in range(805,996,10):
  pause_if_requested(torch.cuda.synchronize)
  reset(k)
  if kind=='clip':
   np.savez(out/f'prior_{k}.npz',a=view(o.assembly.local.prior0).cpu().numpy(),b=view(o.assembly.local.prior1).cpu().numpy())
  pending=None
  for j in range(1,17):
   graph.replay()
   if pending is not None:
    np.savez(out/f'{kind}_{k}_{j-1}.npz',**pending,next_step=op.z.cpu().numpy(),next_res=res.cpu().numpy(),alpha=state.search.stats[0,0].item())
   if j<10 or j==16:continue
   assert not status[0,2].item() and not diag.any().item() and state.result[0].item()
   slots=view(h.rows)[0,:int(status[0,1])].long()
   slots=slots[slots>=0]
   slots=slots[view(o.contact.compliance).reshape(-1)[slots]>0]
   same=(view(h.keys)[0,:,slots]==op.keys[0,:,slots]).all(0)
   record={name:value[slots] for name,value in before.items()}
   record.update(zip(['force','last_g','last_dx','scale','pretrial'],inputs))
   record.update(same=same,post=packet[slots],post_state=view(h.state)[0,slots],
                 data=view(h.data)[0].T[slots],old=op.old[slots],
                 c=view(o.contact.compliance).reshape(-1)[slots],trial=trial,
                 z=op.z,bulk=op.free.r[:n],mass=mass,grad=grad,res=res,
                 inert=(trial[:n]-inertia)*mass*90000)
   if area_enabled:record['area']=view(o.contact.area_weight).reshape(-1)[slots]
   pending=dict(**{key:value.cpu().numpy() for key,value in record.items()},
            freeze=freeze,q=inverse,width=width,ref=refs[(k-605)//10])
  print(kind,k,flush=True)
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):
  for model in ('clip','linear'):
   run(model)
