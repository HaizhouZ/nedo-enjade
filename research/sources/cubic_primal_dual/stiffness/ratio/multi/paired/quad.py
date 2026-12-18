from pathlib import Path
import torch as t,numpy as np,json,hashlib
from nedo.nn.network import LearnedOptimizer,MeshGraph
t.set_grad_enabled(False)
t.backends.cuda.matmul.allow_tf32=False
t.manual_seed(1729)
t.set_default_device('cuda')
paths={'official05':Path.home()/'Documents/nedo-official/checkpoints/2026-12-05.pt',
       'official08':Path.home()/'Documents/nedo-official/checkpoints/2026-12-08.pt',
       'FB500':Path('../../../../../official_fb/train/weights_500000.pt')}
nets={}
for name,path in paths.items():
 w=t.load(path,weights_only=True,map_location='cpu')
 model=LearnedOptimizer(**w['config']['network']).eval()
 model.load_state_dict(w['network'],strict=True)
 print(name,path,hashlib.sha256(path.read_bytes()).hexdigest())
 assert model.initial_scale==1.e-4
 nets[name]=model
N=32;n=N*N
mesh=t.arange(n).reshape(N,N)
dot=lambda x,y:(x*y).sum((1,2),keepdim=True)
def run(tri):
 edges=[(mesh[1:,:],mesh[:-1,:]),(mesh[:,1:],mesh[:,:-1])]
 if tri: edges.append((mesh[1:,1:],mesh[:-1,:-1]))
 U,V=[t.cat([a.flatten() for a in side]) for side in zip(*edges)]
 nbr=t.stack([t.cat([U,V]),t.cat([V,U])])
 lap=t.zeros(n,n,dtype=t.double)
 lap[nbr[0],nbr[1]]=-1
 deg=-lap.sum(1)
 lap.diagonal().copy_(deg)
 vals,Q=t.linalg.eigh(lap)
 assert vals[0].abs()<1e-10
 print('top',tri,float(vals[-1]))
 count=16
 conds=[10,30,100,300,1000,3000,10000]
 g=t.Generator(device='cuda').manual_seed(73021)
 noise=t.randn(count,n,3,generator=g,dtype=t.double)
 def scale(x):return x/(dot(x,x)/(3*n)).sqrt()
 smooth=scale(Q[:,:64]@(Q[:,:64].T@noise))
 flat=scale(noise)
 kinds=['iid','smooth','gradient','small','large']
 B=count*len(kinds)
 graph=MeshGraph.build((nbr[:,None]+t.arange(B)[None,:,None]*n).reshape(2,-1),B*n)
 pinned=t.zeros(n,dtype=t.bool)
 rows={}
 for cond in conds:
  k=(cond-1)/vals[-1]
  A=t.eye(n,dtype=t.double)+k*lap
  D=A.diagonal()[None,:,None]
  # Solve in error coordinates. The minimum is zero, without cancellation at tiny energy gaps.
  def op(x):return A@x
  def e(x):return dot(x,op(x))
  byforce=scale(Q@((Q.T@noise)/(1+k*vals[:,None])))
  x0=t.cat([flat,smooth,byforce,.1*flat,10*flat])*1.e-3
  e0=e(x0)
  for alg in ['GD','Jacobi','CG','PCG',*nets]:
   x=x0.clone()
   record=[]
   if alg in nets:
    net=nets[alg]
    hist=net.initial_history(x.float())
   for j in range(51):
    r=-op(x)
    val=dot(-r,x)/e0
    if not j:r0=dot(r,r)
    if j==50:
     record.append(t.cat([val,(dot(r,r)/r0).sqrt(),val*0,val*0],2))
     break
    if alg in nets:
     d,hist=net(gradient=-r.float(),history=hist,pinned=pinned,graph=graph)
     d=d.double()
    else:
     z=r/D if alg in ('Jacobi','PCG') else r
     rho=dot(z,r)
     p=z if j==0 or alg in ('GD','Jacobi') else z+p*(rho/rho0.clamp_min(1e-200))
     rho0=rho
     d=p*(dot(p,r)/e(p).clamp_min(1e-200))
    # Relative error of best signed projection on the current Jacobi direction.
    z=r/D
    err=d-z*(dot(d,z)/dot(z,z).clamp_min(1e-200))
    record.append(t.cat([val,(dot(r,r)/r0).sqrt(),(dot(err,err)/dot(d,d).clamp_min(1e-200)).sqrt(),(e(err)/e(d).clamp_min(1e-200)).sqrt()],2))
    x=x+d
   a=t.stack(record).reshape(51,len(kinds),count,4).cpu().numpy()
   assert np.isfinite(a).all(),(cond,alg)
   rows[f'{cond}_{alg}']=a
  print(cond,{name:'%.2e'%np.median(rows[f'{cond}_{name}'][30,0,:,0]) for name in ['GD','Jacobi','CG','PCG',*nets]})
 np.savez('tri.npz' if tri else 'grid.npz',**rows,kinds=kinds)
run(True);run(False)
