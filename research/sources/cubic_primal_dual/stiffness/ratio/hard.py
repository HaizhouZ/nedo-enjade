from pathlib import Path
import sys,os,inspect,textwrap,csv
out=Path(__file__).resolve().parent
home=out.parents[2]/"nedo-cubic-capacity"
sys.path.insert(0,str(home.parent/'contact3/official_spin_audit/balance'))
from run import *
import nedo
import nedo.solver.graph as sg
job=sys.argv[1]
assert ('hard_src' in nedo.__file__)==job.startswith('hard'),nedo.__file__
import modes
model=w.network
w._fused_cache=None;w.iteration_graph=None
q=native(np.load(base/'rollout/PCG5x8_settled.npz')['q'])
saved=torch.from_numpy(np.load(home/'contraction/init.npy')).to(device)
P=A.P
print(P)
factor=float(os.environ.get("BARRIER","1"))
hard=job.startswith('hard')
def part(N,d,dx,U,rad,K):
 eps=P.friction_eps*P.dt
 active=(d<rad)
 below=(d<rad/2)
 assert (d>0).all()
 dep=(rad-d).clamp_min(0.)
 load=K/rad*dep.square()
 K0=2*K/rad*dep
 t=(rad*.5-d).clamp_min(0.)
 log=(d/(.5*rad)).clamp_max(1).log()
 H=factor*K*(4*t/d+(t/d).square()-2*log)
 if hard:
  load+=factor*K*t*(t/d-2*log)
  K0+=H
 normal=(N*U).sum(-1)
 tan=U-normal[...,None]*N
 slip=dx-(dx*N).sum(-1,keepdim=True)*N
 r=slip.norm(dim=-1)
 z=(r/eps).clamp_max(1)
 kt=.6*load*(2-z)/r.clamp_min(eps)
 kr=.6*load*2*(1-z)/eps
 rad2=(tan*(slip/r.clamp_min(1e-24)[:,None])).sum(-1).square()
 T=kt*tan.square().sum(-1)+(kr-kt)*rad2
 gain=z*(2-z)
 direction=-N+(.6*gain/r.clamp_min(1e-24))[:,None]*slip
 extra=factor*K*t*(t/d-2*log)
 return direction*load[:,None],direction*extra[:,None],K0*normal.square(),T,torch.stack([active.sum(),below.sum(),H.sum(),K0.sum(),d.min()/rad]),H*normal.square()
def measure(s,k,j,g):
 x=s.candidate
 bulk=w.energy.gradient(x,s.inertial,s.positions,None,cloth_pairs=s.collision_snapshot.contacts,cloth_stiffness=0.)
 mass=m.vertex_mass[:,None].double()/P.dt**2
 mat=bulk.double()-mass*(x.double()-s.inertial.double())
 def up(a):
  a=a[inv].double()
  return torch.stack([a[:,0],-a[:,2],a[:,1]],1)
 vz,den,stress=modes.basis(up(x),mass[inv],up(mat))
 V=torch.stack([vz[...,0],vz[...,2],-vz[...,1]],-1)[:,perm]
 prev=(x-s.positions).double()
 y=s.body_contact
 bn=y.collision_normals.double()
 gap=((x[:,None].double()-y.collision_points.double())*bn).sum(2)
 ii,shape=torch.where(gap<P.body_contact_radius)
 cb,eb,nb,tb,Sb,hb=part(bn[ii,shape],gap[ii,shape],prev[ii]-y.collision_displacement[ii,shape].double(),V[:,ii],P.body_contact_radius,P.body_contact_stiffness)
 # use the exact VT and EE pair resolver from the original energy
 p=s.collision_snapshot.contacts
 A.count.zero_()
 A.wp.launch(A.active,len(p.vertex_ids)+len(p.edge_a),inputs=[A.from_torch(x,dtype=A.wp.vec3),w.energy.static[1],w.energy.static[-1],*w.energy._pair_arrays(p),P.cloth_contact_radius,c.solver.edge_eps,A.from_torch(A.ids),A.from_torch(A.weight),A.from_torch(A.sep,dtype=A.wp.vec3),A.from_torch(A.count)],stream=A.warp_stream(device))
 nc=int(A.count.item());assert 0<nc<=A.cap
 ix=A.ids[:nc].long();wt=A.weight[:nc].double();r=A.sep[:nc].double();d=r.norm(dim=1)
 cl,el,nl,tl,Sl,hl=part(r/d[:,None],d,(prev[ix]*wt[...,None]).sum(1),(V[:,ix]*wt[...,None]).sum(2),P.cloth_contact_radius,P.cloth_contact_stiffness)
 def scatter(b,l):
  a=torch.zeros_like(x,dtype=torch.double)
  a.index_add_(0,ii,b)
  a.index_add_(0,ix.flatten(),(l[:,None]*wt[...,None]).reshape(-1,3))
  return a
 check=rms(bulk.double()+scatter(cb,cl)-g.double())
 assert check<1e-5,check
 diff=scatter(eb,el)
 N=nb.sum(1)+nl.sum(1);T=tb.sum(1)+tl.sum(1)
 assert gap.shape[1]==2,gap.shape
 # classify sphere from absolute elevation, verify body order below
 ball=(y.collision_points[ii,shape,1]>.00001)
 body=nb+tb
 return (k,j,rms(g),den,stress,N,T,(nl+tl).sum(1),body[:,ball].sum(1),body[:,~ball].sum(1)),[k,j,float(check),float(rms(diff)),float(rms(g.double()-diff)),*Sb.tolist(),*Sl.tolist(),*((hb.sum(1)+hl.sum(1))/N.clamp_min(1e-20)).tolist()]
def test(weight):
 model.load_state_dict(load(home/weight/'run/weights_500000.pt')['network']);model.eval()
 records=[];extra=[]
 for i,k in enumerate(range(605,1201,10)):
  if k%20!=15:continue
  x=q[k-2].clone();v=(q[k-2]-q[k-3])*300
  s=setup(x,v,u(k));s.history=model.initial_history(x[None])
  g=at(s,saved[i].clone())
  for j in range(16):
   if rep==1 or j in (0,1,5,15):
    row,info=measure(s,k,j,g)
    records.append(row);extra.append(info)
   if j==15:break
   dx,his=w.network_update(w.network_inputs(s,s.candidate))
   w.accept(s,w.evaluate_update(s,u(k),dx,his,compute_energy=False))
   g=grad(s)
 name=(job if job==weight else job+'_swap')+(f'_r{rep}' if rep else '')
 if factor!=1:name+=f"_b{factor}"
 modes.write(out/(name+'.csv'),records)
 with open(out/(name+'_barrier.csv'),'w') as f:
  wr=csv.writer(f);wr.writerow('frame j check delta rms_no_log nb below_b H_b K_b min_b nl below_l H_l K_l min_l z x spin layerZ layerX'.split());wr.writerows(extra)
 print('done',name)
stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(stream):
 for rep in range(0 if factor==1 else 1,5):
  test(job)
  if factor==1:test('w96d1' if hard else 'hard_w96d1')
