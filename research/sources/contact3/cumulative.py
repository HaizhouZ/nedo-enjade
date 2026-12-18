"""CPU counterfactual on the same FB500 trial, raw history and sphere tangential RHS."""
from block_split import *
from nedo.nn.network import LearnedOptimizer,MeshGraph,History
nets={}
step=int(sys.argv[1])
for key,root in [('baseline','../schur_unit/train500'),('contact','train500')]:
 net=LearnedOptimizer().eval()
 net.load_state_dict(t.load(Path(root)/f'weights_{step:06d}.pt',map_location='cpu',weights_only=True)['network'])
 nets[key]=net
@t.inference_mode()
def assess(arg):
 k,j=arg
 a=t.load(base/f'frame{k}-{j}.pt',map_location='cpu',weights_only=False)
 d=np.load(base/f'fb_{k:04d}_{j:02d}.npz')
 p=a['pre'];b=p['rhs'][0];n=len(b)
 assert np.array_equal(d['xyz'],p['trial'][:n].numpy())
 packet=p['packet'];ids=packet[:,:4].contiguous().view(t.int32).long();wt=packet[:,4:8].double()
 hi=t.where(wt!=0,ids,-1).amax(1)
 sel=(hi>=n)&(hi<n+2562)&((ids>=0)&(ids<n)&(wt!=0)).any(1)
 normal=unit(p['st'][sel,4:7].double());F=packet[sel,8:11].double()
 T=F-(F*normal).sum(1,keepdim=True)*normal
 ix=ids[sel];valid=(ix>=0)&(ix<n)
 f=t.zeros_like(b,dtype=t.float64).index_add_(0,ix[valid],(wt[sel,:,None]*T[:,None])[valid])
 K=packet[:,11:17].double()[:,[[0,1,2],[1,3,4],[2,4,5]]]
 valid=(ids>=0)&(ids<n)
 C=t.zeros((n,3,3),dtype=t.double).index_add_(0,ids[valid],(K[:,None]*wt.square()[...,None,None])[valid]).numpy()
 D=d['diag'].astype(float);bulk=D-C
 mat=C+bulk.trace(axis1=1,axis2=2)[:,None,None]*np.eye(3)/3
 assert mat.diagonal(axis1=1,axis2=2).min()>0
 P=t.from_numpy(np.linalg.inv(mat))
 def apply(g):return (P@g.double()[...,None]).squeeze(-1).float()
 e=a['edges'];graph=MeshGraph.build(t.cat([e,e.flip(0)],1),n)
 mask=t.zeros(n,dtype=t.bool)
 w=(np.cross([0.,0.,1.],d['xyz'])*d['mass'][:,None]).ravel()
 z=old[arg]
 out=dict(frame=k,outer=j,exact=float(z['exact']),work=float(z['work']),bj_rot=float(z['bj_rot']),bj_work=float(z['bj_work']))
 bj=np.linalg.solve(D,f.numpy().reshape(n,3,1)).ravel()
 assert np.isclose(w@bj,out['bj_rot'],rtol=1e-6,atol=1e-16)
 r=d['row']
 H=sp.bsr_matrix((d['blocks'].astype(float),d['col'],np.r_[0,np.bincount(r,minlength=n).cumsum()]),shape=(3*n,3*n))
 def mv(v):return H@v+np.einsum('nij,nj->ni',D,v.reshape(n,3)).ravel()
 inv=np.linalg.inv(D)
 force=f.numpy().ravel()
 t0=out['exact'];res=[]
 def add(method,i,v):
  res.append(dict(frame=k,method=method,i=i,rot=w@v,exact=t0,work=force@v/out['work'],residual=np.linalg.norm(force-mv(v))/np.linalg.norm(force)))
 for tag,alpha in [('BJ',1.),('BJhalf',.5),('BJthird',1./3)]:
  u=np.zeros_like(force)
  for it in range(1,31):
   u+=alpha*np.einsum('nij,nj->ni',inv,(force-mv(u)).reshape(-1,3)).ravel()
   add(tag,it,u)
 net=nets['contact']
 paths=[]
 for initial in [b,b-f.float()]:
  g,du,scale=a['hist']
  raw=-initial[None]
  correction=np.zeros_like(force);path=[]
  for it in range(1,31):
   dx,h=net(gradient=apply(raw),history=History(apply(g),du,scale),pinned=mask,graph=graph)
   g,du,scale=raw,dx,h.log_scale
   correction+=dx[0].numpy().ravel()
   path.append(correction.copy())
   raw=t.from_numpy(mv(correction).reshape(1,n,3)).float()-initial[None]
  paths.append(path)
 for it,(u,v) in enumerate(zip(*paths),1):add('NeDO',it,u-v)
 return res
if __name__=='__main__':
 jobs=[arg for arg in old if arg[1]==1]
 with Pool(6) as pool,open(f'cumulative_{step}.csv','w',buffering=1) as h:
  for i,z in enumerate(pool.imap(assess,jobs)):
   if not i:wr=csv.DictWriter(h,fieldnames=z[0]);wr.writeheader()
   wr.writerows(z)
   if i%12==11:print(i+1)
