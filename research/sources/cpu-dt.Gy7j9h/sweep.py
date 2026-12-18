"""CPU only. Test dt in a linear membrane, with a manufactured exact solution."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import csv,math,json,sys
from pathlib import Path
import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import eigsh
import torch
from nedo.nn.network import LearnedOptimizer,MeshGraph
from training.smcg_step import projected_basis,projected_step
torch.set_num_threads(1)
root=Path(__file__).parent
data=Path(sys.argv[1])
with torch.serialization.safe_globals([type(data)]):
 state=torch.load(data/'step-350000.pt',weights_only=True,map_location='cpu')
net=LearnedOptimizer(context_channels=1,direction_only=True).eval()
net.load_state_dict(state['ema']['network'])
panel=list(map(json.loads,open(data/'fixed47/panel.jsonl')))
def setup(i, nonlinear=False):
 z=np.load(panel[i]['path'])
 p=json.loads(str(z['metadata']))['physics']
 free=~z['pinned'].astype(bool)
 xyz=z['rest'][free].astype(float)
 tri=np.where(free,np.cumsum(free)-1,-1)[z['triangles']]
 tri=tri[(tri>=0).all(1)]
 n=len(xyz)
 a,b,c=xyz[tri].transpose(1,0,2)
 norm=lambda x:np.linalg.norm(x,axis=1,keepdims=True)
 u=(b-a)/norm(b-a)
 cross=np.cross(b-a,c-a)
 area=norm(cross).ravel()/2
 v=np.cross(cross/norm(cross),u)
 d=np.stack([b-a,c-a],1)@np.stack([u,v],2)
 grad=np.linalg.inv(d).transpose(0,2,1)
 grad=np.concatenate([-grad.sum(1,keepdims=True),grad],1)
 dx,dy=grad.transpose(2,0,1)
 B=np.stack([dx[:,:,None]*u[:,None],dy[:,:,None]*v[:,None],dy[:,:,None]*u[:,None]+dx[:,:,None]*v[:,None]],1).reshape(-1,3,9)
 nu=.3
 C=p['young']*p['thickness']/(1-nu**2)*np.array([[1,nu,0],[nu,1,0],[0,0,(1-nu)/2]])
 local=(B.transpose(0,2,1)@C@B)*area[:,None,None]
 ids=(3*tri[:,:,None]+np.arange(3)).reshape(-1,9)
 K=sp.coo_matrix((local.ravel(),(np.repeat(ids,9,axis=1).ravel(),np.tile(ids,(1,9)).ravel())),shape=(n*3,n*3)).tocsr()
 mass=np.repeat(np.bincount(tri.ravel(),np.repeat(area,3))*p['density']*p['thickness']/3,3)
 assert mass.min()>0 and abs(K@np.ones(3*n)).max()<1e-8
 inv=sp.diags(mass**-.5)
 lam=eigsh(inv@K@inv,k=1,which='LA',tol=1e-6,return_eigenvectors=False,v0=np.random.default_rng(i).normal(size=3*n))[0]
 edges=np.vstack([tri[:,[j,(j+1)%3]] for j in range(3)])
 edges=np.unique(np.vstack([edges,edges[:,::-1]]),axis=0)
 graph=MeshGraph.build(torch.from_numpy(edges.T.copy()),n)
 pos=(xyz[:,:2]-xyz[:,:2].min(0))/np.ptp(xyz[:,:2],axis=0)
 smooth=np.c_[np.cos(np.pi*pos),np.zeros(n)]
 rough=np.random.default_rng(i+42).normal(size=(n,3));rough[:,2]=0
 nt=lambda x:np.linalg.norm(x)/np.sqrt(n)
 e=smooth/nt(smooth)+.25*rough/nt(rough)
 e=e*.001/nt(e)
 if nonlinear:return xyz,tri,grad,area,C,ids,mass,graph,e.ravel()
 return K,mass,graph,e.ravel(),lam
def mm(e):return float(np.linalg.norm(e)*1000/np.sqrt(e.size//3))
@torch.inference_mode()
def run(i,setup,hz,ctx,method,stiff=1.):
 K,mass,graph,initial,lam=setup
 A=K*stiff+sp.diags(mass*hz**2)
 D=A.diagonal()
 e=initial.copy()
 tensor=lambda a:torch.from_numpy(a.reshape(1,-1,3)).float()
 g=tensor(A@e)
 hist=net.initial_history(g)
 last=torch.zeros_like(g)
 pinned=torch.zeros(g.shape[1],dtype=torch.bool)
 context=torch.full((1,g.shape[1],1),math.log2(120/ctx)/2)
 diag=tensor(D)
 r=-A@e;z=r/D;p=z.copy()
 out=dict(frame=i,hz=hz,context=ctx,stiffness_multiplier=stiff,method=method,kappa=1+stiff*lam/hz**2,mm0=mm(e))
 energy=e@(A@e)
 for k in range(1,51):
  if method=='pcg':
   ap=A@p
   rz=r@z
   if rz>1.e-40:
    alpha=rz/(p@ap)
    e+=alpha*p;r-=alpha*ap;z=r/D;p=z+(r@z)/rz*p
  else:
   g=tensor(A@e)
   direction,hist=net(gradient=g,history=hist,graph=graph,pinned=pinned,node_context=context,local_curvature=diag)
   u,v,second=projected_basis(direction,last)
   mul=lambda q:tensor(A@q.numpy().ravel())
   last=projected_step(u,v,second,g,mul(u),mul(v))
   hist.last_update.copy_(last)
   e+=last.numpy().ravel()
  new=e@(A@e)
  assert np.isfinite(new) and new<=energy*(1+1e-5)+1e-23
  energy=new
  if k in [1,10,20,30,50]:
   out[f'mm{k}']=mm(e);out[f'energy{k}']=energy/2
 return out
if __name__=='__main__':
 with open(root/'sweep.csv','w') as f:
  writer=None
  for i in [0,1,4,16,17,19,20,21,26,45]:
   obj=setup(i)
   for hz in (30,60,120,240,300,480):
    for method,ctx,stiff in dict.fromkeys([('pcg',hz,1.),('net',hz,1.),('net',300,1.),('net',60,1.),('net',hz,(hz/300)**2)]):
     row=run(i,obj,hz,ctx,method,stiff)
     if writer is None:writer=csv.DictWriter(f,fieldnames=row);writer.writeheader()
     writer.writerow(row)
   f.flush();print('done',i,flush=True)
 assert not torch.cuda.is_initialized() and 'enjade' not in sys.modules
 print('CPU only, no enjade')
