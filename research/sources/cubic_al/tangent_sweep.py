from evaluate import *
from sphere import z,q,v,x,n,zup,body
from enjade import SimulationCfg
out=Path('rollout')
zz=np.load('../long_fb/full.npz')
for key in ['x','b','f']: assert np.array_equal(z[key],zz[key])
bodies=zup(zz['body'])
import csv,os,arena
from bulk_energy import ClothBulkEnergy
dest=Path(__file__).resolve().parent/'eval'
@torch.no_grad()
def run(tag):
 pcg=False
 inner=int(tag) if pcg else 8
 cfg=SimulationCfg(dt=1/300,sweeps=1)
 cfg.solver.inner=inner;cfg.solver.linesearch=pcg;cfg.solver.hybrid_dat_coordinates='auto'
 area=arena.Area()
 with area:probe=Probe(clip,300,p.margin,gap=p.gap,fb_width=p.fb_width,material=ShellMaterial(thickness=th,young=E,density=400.,bending_modulus=D),stiffness=p.stiffness,friction=p.friction,check_assembly=pcg,hybrid_dat='auto',cold_reseed=True,quadratic=True,solver_cfg=cfg)
 w,o=probe.world,probe.owner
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
 def dot(a,b):return (a*b).sum(-1)
 def rms(v):return v.norm()/n**.5*1e3
 def inner(x,y):return (x*y).sum()
 def cos(x,y):return inner(x,y)/(x.norm()*y.norm()).clamp_min(1.e-25)
 def parts():
  free.force_only()
  rows=view(h.rows)[0,:int(status[0,1])].long();rows=rows[rows>=0]
  pkt=view(o.assembly.contact_inputs)[0,rows]
  ids=pkt[:,:4].contiguous().view(torch.int32).long();wt=pkt[:,4:8].double()
  st=view(h.state)[0,rows].double()
  lam=st[:,:3];normal=st[:,4:7]
  active=(ids>=0)&(ids<n)&(wt!=0)
  def scatter(f):
   a=torch.zeros(n,3,device='cuda',dtype=torch.double)
   return a.index_add_(0,ids[active],(wt[:,:,None]*f[:,None])[active])
  def normalpart(f):return normal*dot(normal,f)[:,None]
  bulk=-free.r[:n].double()
  fn=normalpart(lam);tn=lam-fn
  cn,ct=scatter(fn),scatter(tn)
  r=bulk+cn+ct
  b=rhs.clone().double()
  err=rms(b-bulk-scatter(pkt[:,8:11].double()))
  assert err<.002+1e-6*rms(b),err
  vn=scatter(normalpart(pkt[:,8:11].double()-lam));vt=b-r-vn
  # Vertices with a nonzero physical contact force, including all of a contact's weighted endpoints.
  load=dot(lam,normal)
  touch=active&(load[:,None]>1.e-6)
  obs=(ids>=n).any(-1)
  m=torch.zeros(n,dtype=torch.bool,device='cuda');m[ids[touch]]=True
  ob=torch.zeros_like(m);ob[ids[touch&obs[:,None]]]=True
  P=r.square().sum(-1)
  K=pkt[:,11:17][:,[0,1,2,1,3,4,2,4,5]].double().view(-1,3,3)
  kn=dot((K@normal[:,:,None]).squeeze(-1),normal)
  kt=(K.diagonal(dim1=1,dim2=2).sum(1)-kn)*.5
  mask=(load>1e-6)&(kn>0)
  packed=[kn[mask].square().mean().sqrt(),kt[mask].square().mean().sqrt(),rms(r),rms(b),rms(vn),rms(vt),cos(r,b),m.double().mean(),P[m].sum()/P.sum(),P[ob].sum()/P.sum(),P.topk(131).values.sum()/P.sum(),rms(b-r)]
  return (r,bulk,cn,ct,b),packed
 folder=Path('../cubic_al/eval/explain')
 reset(605);step();step()
 graph=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
 from enjade.common.fields import Field
 inv=view(o.integration.integers)[0,Field.fb_inverse].view(torch.float32)
 assert abs(inv.item()-.01)<1.e-7
 for level in [50,25,10,150,200]:
  inv.fill_(1./level)
  source='cubic_al'
  ck=torch.load(f'../{source}/train/weights_{tag}.pt',map_location='cpu',weights_only=True)['network']
  net.load_state_dict(ck)
  assert all(torch.equal(v.cpu(),ck[k]) for k,v in net.state_dict().items())
  name='tangent'+str(level)
  with (folder/(name+'.csv')).open('w',buffering=1) as f:
   wr=csv.writer(f)
   wr.writerow('frame j Kn Kt R rhs offset_n offset_t cos_R_rhs vertices active_fraction obstacle_fraction top1pct offset R0 bulk dN dT no_dT no_dN frozen no_bulk cos_step cos_rhs d2_bulk d2_N d2_T orth_bulk orth_N orth_T frozen_rhs'.split())
   for k in range(615,1201,20):
    reset(k)
    assert abs(inv.item()*level-1)<1e-6
    for j in range(1,51):
     take=j in [5,10,15,20,30,50]
     if take:
      (r0,b0,n0,t0,s0),_=parts()
      x0=trial[:n].clone()
     graph.replay()
     if status[0,2].item() or diag.any().item() or not state.result[0].item():
      wr.writerow([k,j]);break
     if not take:continue
     (r,b1,n1,t1,s),vals=parts()
     db=b1-b0;dn=n1-n0;dt=t1-t0
     assert rms(r-r0-db-dn-dt)<1e-6
     dx=(trial[:n]-x0).double()
     v=[db,dn,dt]
     pdeltas=[inner(r+r0,d)/inner(r0,r0) for d in v]
     qdeltas=[inner(r0,d)/inner(r0,r0) for d in v]
     after=vals+[rms(r0),rms(db),rms(dn),rms(dt),rms(r-dt),rms(r-dn),rms(r0+db),rms(r-db),cos(dx,r0),cos(dx,s0),*pdeltas,*qdeltas,rms(s0+db)]
     wr.writerow([k,j,*torch.stack(after).tolist()])
   print(name,'done',flush=True)
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run(sys.argv[1])
