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
 if pcg:
  free=Free(o)
  def step():
   o.solve_outer();o.prepare_outer(0)
 else:
  from native_ls import NativeSearch
  if kind=='linear':
   import linear_input
   linear_input.activate()
  net=LearnedOptimizer().cuda().eval()
  net.load_state_dict(torch.load(('linear500k' if kind=='linear' else 'train')+'/weights_500000.pt',map_location='cpu',weights_only=True)['network'])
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
 from primal_dual import ResidualOperator
 from dynamics_vjp import energy
 from swap_score import dot, stencil
 state.local=ResidualOperator(state.backend,[o],n,True)
 op=state.local.contacts[o]
 for k in (805,905,995):
  reset(k)
  for j in range(1,16):
   step()
   if j not in (1,10,15):continue
   value,g,dyn,a,b,r=state.local.score(state,state.force())
   slots=view(h.rows)[0,:int(status[0,1])].long()
   slots=slots[slots>=0]
   slots=slots[view(o.contact.compliance).reshape(-1)[slots]>0]
   packet=view(o.assembly.contact_inputs)[0,slots].cpu()
   old=op.old[slots].cpu()
   match=(view(h.keys)[0,:,slots]==op.keys[0,:,slots]).all(0).cpu()
   old[~match]=0
   K=old[:,8:17].double().reshape(-1,3,3).transpose(1,2)
   coords=trial.cpu().double()
   data=view(h.data)[0].T[slots].cpu().double()
   normal=torch.nn.functional.normalize(view(h.state)[0,slots,4:7].cpu().double(),dim=1)
   co=view(o.contact.compliance).reshape(-1)[slots].cpu().double()
   mu=data[:,12]
   with torch.enable_grad():
    e=torch.zeros_like(coords,requires_grad=True)
    shell=torch.autograd.grad(energy(coords[:n]+e[:n]),e,create_graph=True)[0][:n]
    bulk=shell+(op.free.r[:n].cpu().double()-shell.detach())+90000*mass.cpu().double()*e[:n]
    lam=old[:,17:20].double()-(K@stencil(old,e)[:,:,None]).squeeze(2)
    L=dot(normal,lam)
    y=stencil(packet,coords+e)
    s=y-data[:,:3];s=s-normal*dot(s,normal)[:,None]
    gap=dot(y,normal)-data[:,15]
    a0=co.sqrt()[:,None]*torch.cat([L[:,None],(lam-normal*L[:,None])/mu[:,None]],1)
    b0=torch.cat([(gap+(I[Field.fb_inverse].view(torch.float32).item()*co*L).clamp_max(I[Field.mesh_width].view(torch.float32).item())+mu*s.norm(dim=1))[:,None],mu[:,None]*s],1)/co.sqrt()[:,None]
    z=dot(a0,a0)+dot(b0,b0)
    hv=2*(a0[:,:1]*a0[:,1:]+b0[:,:1]*b0[:,1:])
    mag=hv.norm(dim=1)
    rt=((z+mag).clamp_min(1e-40).sqrt()+(z-mag).clamp_min(1e-40).sqrt())/2
    phi=torch.cat([rt[:,None],hv/(2*rt[:,None])],1)-a0-b0
    from dynamics_vjp import scatter
    residual=bulk-scatter(packet,lam)
    objective=.5*(residual.square().sum()+phi.square().sum())
    grad=torch.autograd.grad(objective,e)[0][:n]
    err=(g[0].cpu().double()-grad).norm()/grad.norm()
    print(k,j,float(err),float(objective),float(value),flush=True)
    assert err<.002
    torch.testing.assert_close(value.cpu().double()[0],objective.detach(),rtol=.001,atol=.00001)
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run('clip')
