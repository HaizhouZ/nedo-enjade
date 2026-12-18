from pathlib import Path
import sys,os,inspect,textwrap,csv
out=Path(__file__).resolve().parent
home=out.parents[3]/"nedo-cubic-capacity"
sys.path.insert(0,str(home.parent/'contact3/official_spin_audit/balance'))
from run import *
import nedo
import nedo.solver.graph as sg
job=sys.argv[1]
assert ('hard_src' in nedo.__file__)==job.startswith('hard'),nedo.__file__
sys.path.insert(0,str(out.parent))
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
 if hard:assert (d>0).all()
 K=K*mult
 dep=(rad-d).clamp_min(0.)
 load=K/rad*dep.square()
 K0=2*K/rad*dep
 t=(rad*.5-d).clamp_min(0.) if hard else torch.zeros_like(d)
 d=d.clamp_min(1e-30)
 log=(d/(.5*rad)).clamp_max(1).log() if hard else torch.zeros_like(d)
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
 return direction*load[:,None],direction*extra[:,None],K0*normal.square(),T,torch.stack([active.sum(),below.sum(),H.sum(),K0.square().sum(),d.min()/rad]),H*normal.square()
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
 assert check<max(1e-5,2e-6*float(rms(g))),check
 diff=scatter(eb,el)
 N=nb.sum(1)+nl.sum(1);T=tb.sum(1)+tl.sum(1)
 nr=Sb[0]+Sl[0]
 return torch.stack([rms(g)*1000,rms(g)*1000,N[0]/den[0],N[3]/den[3],T[3]/den[3],nr,((Sb[3]+Sl[3])/nr).sqrt(),check,Sb[1]+Sl[1],(hb.sum(1)+hl.sum(1))[3]/den[3]])
def test():
 global mult
 model.load_state_dict(load(home/job/'run/weights_500000.pt')['network']);model.eval()
 tag='hard' if hard else 'cubic'
 levels=list(map(float,os.environ.get('LEVELS','0.0625,0.125,0.25,0.5,1,2,4,8,16').split(',')))
 if 'BARRIER' in os.environ:tag='barrier'
 for rep in range(int(os.environ.get('BEGIN','0')),int(os.environ.get('NREP','1'))):
  for mult in levels:
   opts=dict(body_stiffness=float(P.body_contact_stiffness*mult),cloth_stiffness=float(P.cloth_contact_stiffness*mult))
   records=[]
   for i,k in enumerate(range(605,1201,10)):
    if k%20!=15:continue
    x=q[k-2].clone();v=(q[k-2]-q[k-3])*300
    s=setup(x,v,u(k));s.history=model.initial_history(x[None])
    s.candidate=saved[i].clone();s.collision_snapshot=w.detect(s.candidate)
    for j in range(16):
     params=w.network_inputs(s,s.candidate,**opts)
     g=params['gradient'][0]
     if j in (0,1,2,3,5,10,15):row=measure(s,k,j,g)
     else:
      row=torch.full((10,),float('nan'),device=device,dtype=torch.double)
      row[0:2]=rms(g)*1000
     records.append(row)
     if j==15:break
     dx,his=w.network_update(params)
     w.accept(s,w.evaluate_update(s,u(k),dx,his,compute_energy=False,**opts))
   arr=torch.stack(records).cpu().numpy()
   assert np.isfinite(arr[:,:2]).all()
   label=factor if tag=='barrier' else mult
   with open(out/f'{tag}_{label:g}_{rep}.csv','w') as f:
    wr=csv.writer(f);wr.writerow('frame j res rhs chiZ chiL chiT n K_rms check nb chiBarrier'.split())
    for i,row in enumerate(arr):wr.writerow([615+(i//16)*20,i%16,*row])
   print(tag,label,rep,np.median(arr.reshape(30,16,-1)[:,[0,1,3,5,15],0],0).round(3),flush=True)
stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(stream):test()
