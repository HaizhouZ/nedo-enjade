import sys,csv
from pathlib import Path
import torch as t,numpy as np,scipy.sparse as sp
from multiprocessing import Pool
base=Path('../rotation_merit')
def outer(x):return x[...,None]*x[...,None,:]
def norm(x):return x.norm(dim=-1).clamp_min(1e-24)
def unit(x):return x/norm(x)[...,None]
def dot(x,y):return (x*y).sum(-1)
cross=t.linalg.cross
def elastic(a,n):
 X=a['pre']['trial'].double()
 e=a['elements'].view(t.int32)
 tr,be=[r[(r[:,0]>=0)&(r[:,1]>=0)&(r[:,0]<n)] for r in e.split([a['tri'],len(e)-a['tri']])]
 assert (tr[:,6]==1).all() and (be[:,6]==1).all()
 i=tr[:,:3].long()
 f=tr.view(t.float32).double()
 r=f[:,7:11].reshape(-1,2,2)
 m=t.cat([-r.sum(1,keepdim=True),r],1)
 A,B=(m.transpose(1,2)@X[i]).unbind(1)
 mu,lam,alpha,area=f[:,[11,14,15,16]].T
 J=norm(cross(A,B));N=unit(cross(A,B));stress=lam*(J-alpha)
 base=.5*((mu+stress).relu()+(mu-stress).relu())
 u,v=m.unbind(2);dp=u*u+v*v
 nc=(base-mu)[:,None]*dp-(stress.relu()/J)[:,None]*(u[...,None]*B[:,None]-v[...,None]*A[:,None]).square().sum(2)
 ga=u[...,None]*cross(B,N)[:,None]+v[...,None]*cross(N,A)[:,None]
 diag=area[:,None,None,None]*(lam[:,None,None,None]*outer(ga)+(base[:,None]*dp)[...,None,None]*t.eye(3)-outer(N)[:,None]*nc[...,None,None])
 E=t.zeros((n,3,3),dtype=t.double).index_add_(0,i.flatten(),diag.flatten(0,1))
 i=be[:,:4].long();f=be.view(t.float32).double()
 x,y,z,w=X[i].unbind(1);edge=w-z;axis=unit(edge);a,b,c,d=z-x,w-x,w-y,z-y
 r,s=cross(a,b),cross(c,d)
 p,q=unit(r)/norm(r)[:,None],unit(s)/norm(s)[:,None]
 g=t.stack([-norm(edge)[:,None]*p,-norm(edge)[:,None]*q,dot(axis,b)[:,None]*p+dot(axis,c)[:,None]*q,-dot(axis,a)[:,None]*p-dot(axis,d)[:,None]*q],1)
 E.index_add_(0,i.flatten(),((f[:,7]*f[:,11])[:,None,None,None]*outer(g)).flatten(0,1))
 return E.numpy()
old={(int(z['frame']),int(z['outer'])):z for z in csv.DictReader(open('../schur_unit/friction130.csv'))}
def run(arg):
 k,j=arg
 a=t.load(base/f'frame{k}-{j}.pt',map_location='cpu',weights_only=False)
 d=np.load(base/f'fb_{k:04d}_{j:02d}.npz')
 p=a['pre'];b=p['rhs'][0];n=len(b)
 assert np.array_equal(d['xyz'],p['trial'][:n].numpy())
 packet=p['packet'];ids=packet[:,:4].contiguous().view(t.int32).long();wt=packet[:,4:8].double()
 hi=t.where(wt!=0,ids,-1).amax(1)
 sel=(hi>=13005)&(hi<15567)&((ids>=0)&(ids<n)&(wt!=0)).any(1)
 normal=unit(p['st'][sel,4:7].double());F=packet[sel,8:11].double()
 T=F-(F*normal).sum(1,keepdim=True)*normal
 ix=ids[sel];valid=(ix>=0)&(ix<n)
 f=t.zeros_like(b,dtype=t.float64).index_add_(0,ix[valid],(wt[sel,:,None]*T[:,None])[valid]).numpy().ravel()
 K=packet[:,11:17].double()[:,[[0,1,2],[1,3,4],[2,4,5]]]
 def contact(use):
  valid=(ids>=0)&(ids<n)&use[:,None]
  return t.zeros((n,3,3),dtype=t.double).index_add_(0,ids[valid],(K[:,None]*wt.square()[...,None,None])[valid]).numpy()
 S=contact(sel);C=contact(hi<n);G=contact(hi>=15567)
 M=d['mass'].astype(float)[:,None,None]*90000*np.eye(3)
 E=elastic(a,n);D=d['diag'].astype(float);r=d['row']
 R=M+E+S+C+G
 err=np.linalg.norm(R-D)/np.linalg.norm(D)
 rowerr=(np.linalg.norm(R-D,axis=(1,2))/np.linalg.norm(D,axis=(1,2))).max()
 assert err<1e-5 and rowerr<1e-4,(k,j,err,rowerr)
 H=sp.bsr_matrix((d['blocks'].astype(float),d['col'],np.r_[0,np.bincount(r,minlength=n).cumsum()]),shape=(n*3,n*3))
 w=(np.cross([0.,0.,1.],d['xyz'])*d['mass'][:,None]).ravel()
 z=old[arg]
 out=dict(frame=k,outer=j,err=err,rowerr=rowerr,exact=float(z['exact']),work=float(z['work']),ground=np.linalg.norm(G))
 methods=dict(mass=M,elastic=E,bulk=M+E,contact_mass=M+S+C+G,ball_mass=M+S,bulk_ball=M+E+S,bulk_cloth=M+E+C+G,full=D,scalar=D*np.eye(3),iso=D.trace(axis1=1,axis2=2)[:,None,None]*np.eye(3)/3,iso_contact=M+E+(S+C+G).trace(axis1=1,axis2=2)[:,None,None]*np.eye(3)/3,iso_elastic=M+S+C+G+E.trace(axis1=1,axis2=2)[:,None,None]*np.eye(3)/3)
 def iso(B):return B.trace(axis1=1,axis2=2)[:,None,None]*np.eye(3)/3
 methods.update(iso_ball=M+E+iso(S)+C+G,iso_cloth=M+E+S+iso(C)+G,iso_ground=M+E+S+C+iso(G),no_ground=M+E+S+C,no_cloth=M+E+S+G)
 # Pure contact blocks can be singular. Use a pseudoinverse on loaded vertices.
 loaded=(f.reshape(-1,3)!=0).any(1)
 A=(S+C+G)[loaded];out['singular']=np.mean(np.linalg.eigvalsh(A)[:,0]<1e-8)
 for tag,B in list(methods.items())+[('contact',None)]:
  u=np.zeros((n,3))
  inv=np.linalg.pinv(A,hermitian=True,rcond=1e-10) if B is None else np.linalg.inv(B[loaded])
  u[loaded]=np.einsum('nij,nj->ni',inv,f.reshape(n,3)[loaded])
  v=u.ravel();work=f@v;curv=v@(H@v)+np.einsum('ni,nij,nj->',u,D,u)
  out[tag+'_rot']=w@v;out[tag+'_work']=work;out[tag+'_gain']=(2*work-curv)/out['work']
  out[tag+'_best']=work**2/(curv*out['work'])
  if tag=='full':
   assert np.isclose(w@v,float(z['bj_rot']),rtol=1e-7,atol=1e-17)
   assert np.isclose(work,float(z['bj_work']),rtol=1e-7,atol=1e-17)
 return out
if __name__=='__main__':
 with Pool(6) as pool,open('block_split.csv','w',buffering=1) as h:
  for i,z in enumerate(pool.imap(run,old)):
   if not i:wr=csv.DictWriter(h,fieldnames=z);wr.writeheader();print(z)
   wr.writerow(z)
   if i%60==59:print(i+1)
