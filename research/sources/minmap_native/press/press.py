from pathlib import Path
from types import SimpleNamespace
from dataclasses import asdict
import sys,os,csv,numpy as np
from evaluate import *
from training.enjade_recorded_rollout import RecordedClip,Physics
from enjade import SimulationCfg
from enjade.common.fields import Field
from bulk_energy import ClothBulkEnergy
import arena
root=Path(__file__).resolve().parent
job=sys.argv[1]
pcg=job.endswith('pcg')
flag=sys.argv[2]
L=4
side=25
nv=side**2
n=L*nv
th=.001
pad=.000005
E=52000.
D=.003*1.1/50
p=Physics(300.,th,.0005,.0005 if flag=="wide" else .0001,.0005,E,400.,D*12*(1-.3**2)/(E*th**3),.6,100.)
def grid(N,w,level,dx,dy,flip=False):
 a=np.linspace(-w/2,w/2,N)
 x,y=np.meshgrid(a+dx,a+dy)
 xyz=np.stack([x,y,np.full_like(x,level)],-1).reshape(-1,3).astype('f')
 i=np.arange(N*N).reshape(N,N)[:-1,:-1].ravel()
 tri=np.vstack([np.stack([i,i+1,i+N+1],1),np.stack([i,i+N+1,i+N],1)]).astype('i')
 return SimpleNamespace(vertices=xyz,faces=np.ascontiguousarray(tri[:,::-1] if flip else tri))
class Press(RecordedClip):
 def __init__(self):
  self.materials=None;self.meta=dict(family='human_prescribed',physics=asdict(p))
  self.fixed=[(grid(side,.24,.03*l,.0017*l,-.0009*l),False,l) for l in range(L)]
  self.fixed+=[(grid(10,.32,-.04,0.,.0003),True,L),(grid(10,.32,.18,.001,0.,True),True,L+1)]
  self.rest=np.vstack([m.vertices for m,_,_ in self.fixed])
  self.faces=np.vstack([m.faces+(j*nv if j<L else n+(j-L)*100) for j,(m,_,_) in enumerate(self.fixed)])
  self.pinned=np.arange(len(self.rest))>=n;self.labels=(~self.pinned).astype('i')
 def timestep(self,frame,dt):return self.state
 def historical_seed(self,frame):return np.zeros_like(self.rest),np.zeros_like(self.rest)
 def build(self,excess,slack,speed,tilt=0.,phase=0.):
  # excess is the initial clearance per interface above the hard limit, in micrometres.
  hard=p.gap-.0001 # identical plate motion even when changing compliance width
  lower=L*th+2*pad+(L+1)*hard
  q=self.rest.copy();v=np.zeros_like(q)
  for l in range(L):
   a=q[l*nv:(l+1)*nv]
   a[:,2]=pad+(l+.5)*th+(l+1)*(hard+excess*1e-6)
   a[:,0]+=.00025*np.sin(phase+l)
   a[:,1]+=.00022*np.cos(phase+l)
  q[n:n+100,2]=0.
  q[n+100:,2]=lower+(L+1)*excess*1e-6
  y=q.copy()
  y[n+100:,2]=lower+slack*1e-6+tilt*1.e-6*(.5+y[n+100:,0]/.32)
  v[:n,2]=-speed
  self.state=q,v,y
  return self.state
clip=Press()
if flag=='pilot':
 cases=[(ex,slack,speed,0.,.3) for speed in [0.,.5,1.5] for ex in [100,180,400,800] for slack in [20.,100.]]
else:
 cases=[tuple(c) for c in np.load(root/f'{flag}_cases.npy')]
view=torch.from_dlpack
@torch.no_grad()
def run():
 cfg=SimulationCfg(dt=1/300,sweeps=1)
 cfg.solver.inner=20;cfg.solver.linesearch=pcg;cfg.solver.hybrid_dat_coordinates='auto'
 area=arena.Area()
 with area:probe=Probe(clip,300,p.margin,gap=p.gap,fb_width=p.fb_width,material=ShellMaterial(thickness=th,young=E,density=400.,bending_modulus=D),stiffness=p.stiffness,friction=p.friction,check_assembly=pcg,hybrid_dat='auto',cold_reseed=True,quadratic=True,solver_cfg=cfg)
 w,o=probe.world,probe.owner
 q,v,y=clip.build(*cases[0]);w.set_kinematics(q,v);w.set_targets(y)
 I=view(o.integration.integers)[0]
 off=int(I[Field.collision_thickness]);pads=view(o.integration.scalars)[0,off:off+len(q)]
 inv=I[Field.fb_inverse].view(torch.float32).item()
 width=I[Field.mesh_width].view(torch.float32).item()
 form=int(I[Field.contact_normal_form])
 print(job,form,inv,width,pads.unique().tolist(),flush=True)
 assert form==(-1 if job.startswith('M') else -2) and abs(width-p.fb_width)<1e-8
 assert abs(inv-.01)<1e-7 and torch.allclose(pads[:n],torch.full_like(pads[:n],.0005)) and torch.allclose(pads[n:],torch.full_like(pads[n:],pad))
 status,diag=map(view,(o.integration.status,o.assembly.data.diagnostic))
 trial=view(o.integration.trial).view(-1,3);h=o.contact.history
 if pcg:
  def step():o.solve_outer();o.prepare_outer(0)
 else:
  net=LearnedOptimizer().cuda().eval()
  ckpt='../official_fb/train/weights_500000.pt' if job.startswith('FB') else 'train/weights_500000.pt'
  net.load_state_dict(torch.load(ckpt,map_location='cpu',weights_only=True)['network'])
  state=fb.WorldBatch([AcceptedSample('press',p,{'frame':0},probe)],net,1)
  state.use_secant=False
  def step():state.step(False)
 free=ClothBulkEnergy(o,trial,n)
 def reset(i):
  q,v,y=clip.build(*cases[i]);probe.prepare(i)
  if not pcg:state.prepare([0],[0])
  return torch.as_tensor(y,device='cuda')
 def stats(i,j,target):
  free.force_only()
  rows=view(h.rows)[0,:int(status[0,1])].long();rows=rows[rows>=0]
  pkt=view(o.assembly.contact_inputs)[0,rows]
  ids=pkt[:,:4].contiguous().view(torch.int32).long();wt=pkt[:,4:8].double()
  valid=wt!=0
  s=view(h.state)[0,rows].double()
  normal=s[:,4:7];lam=s[:,:3]
  cloth=(ids>=0)&(ids<n)&valid
  r=-free.r[:n].double()
  forces=wt[...,None]*lam[:,None]
  r.index_add_(0,ids[cloth],forces[cloth])
  xw=(trial[ids.clamp_min(0)].double()*wt[...,None]).sum(1)
  depth=view(h.data)[0,15,rows].double()-(normal*xw).sum(1)
  load=(lam*normal).sum(1).clamp_min(0.)
  compliance=view(o.contact.compliance).reshape(-1)[rows].double()
  hard=(load>1e-8)&(inv*compliance*load>=width)&(compliance>0)
  lo=(ids>=n)&(ids<n+100)&valid
  hi=(ids>=n+100)&valid
  reacts=[forces[:,:,2][a].sum() for a in (lo,hi)]
  mx=lambda x:torch.cat([x,load.new_zeros(1)]).max()
  mid=~(lo|hi).any(1)
  vals=[r.norm()/n**.5*1000,r.sum(0).norm(),-reacts[0],reacts[1],load[mid].sum(),load.sum(),load[hard].sum(),hard.sum(),
        mx(depth-width)*1e6,mx(depth-p.gap)*1e6,(trial[n:]-target[n:]).abs().max()*1e6,trial[:n,2].min()*1e6,trial[:n,2].max()*1e6]
  for a in [lo.any(1),mid,hi.any(1)]:vals.extend([load[a].sum(),load[a&hard].sum()])
  return torch.stack(vals).tolist()
 reset(0);step();step()
 graph=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
 keep=[1,5,10,15,20,25,30,35,40,45,50]
 save=[15,30,40,50]
 xs=np.full((len(save),len(cases),len(q),3),np.nan,'f')
 with open(root/f'{flag}_{job}.csv','w',buffering=1) as fp:
  wr=csv.writer(fp)
  wr.writerow('i j extra slack speed tilt phase R_mN netN bottomN topN innerN load hardload nhard over physical target_error zlo zhi bottom bottom_h inner inner_h top top_h'.split())
  for i,c in enumerate(cases):
   target=reset(i)
   for j in range(1,51):
    graph.replay()
    if j not in keep:continue
    if status[0,2].item() or diag.any().item() or (not pcg and not state.result[0].item()):
     print('invalid',i,c,j,status.tolist(),diag.tolist(),flush=True);break
    v=stats(i,j,target)
    assert np.isfinite(v).all()
    wr.writerow([i,j,*c,*v])
    if j in save:xs[save.index(j),i]=trial.cpu().numpy()
   if i%10==0:print(job,i,j,flush=True)
 np.savez(root/f'{flag}_{job}.npz',q=xs,save=save,faces=clip.faces,params=cases,nv=nv)
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run()
