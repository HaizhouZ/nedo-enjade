from pathlib import Path
# Same grid and exact initial errors as the triangle sweep.
from pathlib import Path
import torch as t,numpy as np,json,hashlib
from nedo.nn.network import LearnedOptimizer,MeshGraph
t.set_grad_enabled(False)
t.backends.cuda.matmul.allow_tf32=False
t.manual_seed(1729)
t.set_default_device('cuda')

from models import allpaths,loadnet
nets={k:loadnet(k,LearnedOptimizer) for k in allpaths}
N=32;n=N*N
dot=lambda x,y:(x*y).sum((1,2),keepdim=True)
import json
weights={}
extra=[]

mesh=t.arange(n).reshape(N,N)
edges=[(mesh[1:,:],mesh[:-1,:]),(mesh[:,1:],mesh[:,:-1]),(mesh[1:,1:],mesh[:-1,:-1])]
U,V=[t.cat([a.flatten() for a in side]) for side in zip(*edges)]
nbr=t.stack([t.cat([U,V]),t.cat([V,U])])
lap=t.zeros(n,n,dtype=t.double);lap[nbr[0],nbr[1]]=-1
deg=-lap.sum(1);lap.diagonal().copy_(deg)
top=t.linalg.eigh(lap)[0][-1]
B=16
g=t.Generator(device='cuda').manual_seed(73021)
x0=t.randn(B,n,3,generator=g,dtype=t.double);x0=x0/(dot(x0,x0)/(3*n)).sqrt()*.001
pin=t.zeros(n,dtype=t.bool)
graph=MeshGraph.build((nbr[:,None]+t.arange(5*B)[None,:,None]*n).reshape(2,-1),5*B*n)
single=MeshGraph.build(nbr,n)
def mean(x):
 return single.neighbor_mean(x.transpose(0,1).reshape(n,-1).contiguous().float()).double().reshape(n,B,3).transpose(0,1)
def solve(G):
 a=G[...,1:,1:];b=G[...,1:,0];s=1/np.sqrt(np.maximum(a.diagonal(axis1=-1,axis2=-2),1e-90))
 return s*np.einsum('...ij,...j->...i',np.linalg.pinv(a*s[...,None,:]*s[...,None],hermitian=True,rcond=1e-9),s*b)
rows=[];paths=[]
for cond in [100,1000,10000]:
 k=(cond-1)/top;D=1+k*deg[None,:,None]
 A=t.eye(n,dtype=t.double)+k*lap
 def op(x):
  return (A@x.transpose(0,1).reshape(n,-1)).view(n,B,-1).transpose(0,1)
 def basis(x,s):
  z=-op(x)/D
  return [z,s,mean(z),mean(s)]
 for name,net in nets.items():
  hist=net.initial_history(x0.float().repeat(5,1,1))
  x=x0.clone();s=t.zeros_like(x)
  steps=[];grams=[]
  for i in range(30):
   d,hist=net(gradient=(A@x).float().repeat(5,1,1),history=hist,pinned=pin,graph=graph)
   d=d[:B].double();Z=[d]+basis(x,s)
   M=t.stack(Z,1).flatten(2);AM=t.stack([op(z) for z in Z],1).flatten(2)
   G=M@AM.transpose(1,2);grams.append(G/G[:,0:1,0:1])
   x=x+d;s=d;steps.append(x-x0)
  G=t.stack(grams,1).cpu().numpy()
  ref=t.stack(steps,1)
  check=(dot(x,op(x))/dot(x0,op(x0))).flatten().cpu().numpy()
  if name in ('05','08','fb'):
   fid='FB500' if name=='fb' else 'official'+name
   old=np.load('../tri.npz')[f'{cond}_{fid}'][30,0,:,0]
   np.testing.assert_allclose(check,old,rtol=1e-6)
  else:old=check
  print('E30',cond,name,np.median(check))
  print(cond,name,'E30 rel diff',np.max(abs(check/old-1)))
  raw=t.diff(t.cat([t.zeros_like(ref[:,:1]),ref],1),dim=1)
  oldx=t.cat([t.zeros_like(ref[:,:1]),ref[:,:-1]],1)+x0[:,None]
  energies=(dot(x0,op(x0))).flatten()
  for j in range(30):
   e0=oldx[:,j];de=raw[:,j]
   left=(dot(e0+de,op(e0+de)).flatten()/energies)
   linear=dot(-op(e0),de).flatten()
   factor=2*linear/dot(de,op(de)).flatten()
   alpha=G[:,j,1,0]/G[:,j,1,1]
   q=G[:,j,1,0]*alpha
   for seed,vals in enumerate(t.stack([left,linear,factor],1).cpu().numpy()):
    extra.append([name,cond,seed,j+1,*vals,alpha[seed],q[seed],q[seed] if alpha[seed]>0 else 0])
  for width in [1,2,4]:
   a=G[:,:,:width+1,:width+1]
   W=solve(a[:8].mean((0,1)))
   weights[f'{cond}_{name}_{width}']=W.tolist()
   y=a[8:]
   oracle=(solve(y)*y[...,1:,0]).sum(-1)
   fixed=2*y[...,1:,0]@W-np.einsum('i,btij,j->bt',W,y[...,1:,1:],W)
   x=x0.clone();s=t.zeros_like(x);pred=[]
   for i in range(30):
    s=sum(w*v for w,v in zip(W,basis(x,s)))
    x=x+s;pred.append(x-x0)
   out=t.stack(pred,1)
   def rms(v):return v.square().sum((2,3)).sqrt()
   gap=rms(out-ref)[8:];den=rms(ref)[8:]
   diff=gap.norm(dim=1)/den.norm(dim=1)
   for j in range(8):
    rows.append([cond,name,width,j+8,oracle[j].mean(),fixed[j].mean(),float(diff[j]),check[j+8]])
   for step in range(30):
    paths.append([cond,name,width,step+1,oracle[:,step].mean(),fixed[:,step].mean(),np.median((gap[:,step]/den[:,step]).cpu().numpy())])
import csv
with open('qsteps.csv','w') as f:
 w=csv.writer(f);w.writerow(['model','kappa','seed','step','energy','linear','ratio','alpha','signed','positive']);w.writerows(extra)
for fn,a,fields in [('qfit.csv',rows,'seed_index'),('qpaths.csv',paths,'step')]:
 with open(fn,'w') as f:
  w=csv.writer(f);w.writerow(['kappa','model','terms',fields,'oracle','fixed','path_err']+(['energy30'] if fields=='seed_index' else []));w.writerows(a)

Path('quad_weights.json').write_text(json.dumps(weights,indent=2))
