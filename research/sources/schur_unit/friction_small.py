import sys,csv,os
sys.path.insert(0,'../spatial_direct')
from solve import solve
from pathlib import Path
import torch as t,numpy as np,scipy.sparse as sp
from nedo.nn.network import LearnedOptimizer,MeshGraph,History
from multiprocessing import Pool
base=Path('../rotation_merit')
nets={}
for tag,path in [('old','../official_fb/train/weights_500000.pt'),('merit','../merit_unit/train500/weights_130000.pt'),('schur','train500/weights_130000.pt')]:
 net=LearnedOptimizer().eval()
 net.load_state_dict(t.load(path,map_location='cpu',weights_only=True)['network'])
 nets[tag]=net
@t.inference_mode()
def run(arg):
 k,j=arg
 a=t.load(base/f'frame{k}-{j}.pt',map_location='cpu',weights_only=False)
 d=np.load(base/f'fb_{k:04d}_{j:02d}.npz')
 p=a['pre'];b=p['rhs'][0];n=len(b)
 assert np.array_equal(d['xyz'],p['trial'][:n].numpy())
 packet=p['packet'];ids=packet[:,:4].contiguous().view(t.int32).long();wt=packet[:,4:8]
 hi=t.where(wt!=0,ids,-1).amax(1)
 sel=(hi>=13005)&(hi<15567)&((ids>=0)&(ids<n)&(wt!=0)).any(1)
 normal=p['st'][sel,4:7].double();F=packet[sel,8:11].double()
 normal=t.nn.functional.normalize(normal,dim=1)
 T=F-(F*normal).sum(1,keepdim=True)*normal
 ix=ids[sel];valid=(ix>=0)&(ix<n)
 f=t.zeros_like(b,dtype=t.float64).index_add_(0,ix[valid],(wt[sel,:,None]*T[:,None])[valid]).numpy().ravel()
 assert np.linalg.norm(f)>0
 D=d['diag'].astype(float);r=d['row']
 H=sp.bsr_matrix((d['blocks'].astype(float),d['col'],np.r_[0,np.bincount(r,minlength=n).cumsum()]),shape=(n*3,n*3)).tocsr()
 H+=sp.bsr_matrix((D,np.arange(n),np.arange(n+1)),shape=H.shape).tocsr()
 H=(H+H.T)*.5
 ref=solve(H,f.copy());err=np.linalg.norm(H@ref-f)/np.linalg.norm(f)
 assert err<1e-6,err
 w=(np.cross([0.,0.,1.],d['xyz'])*d['mass'][:,None]).ravel()
 res=dict(frame=k,outer=j,count=int(sel.sum()),err=err,exact=w@ref,work=f@ref)
 def add(tag,u):
  res[tag+'_rot']=w@u
  res[tag+'_work']=f@u
  res[tag+'_cos']=u@ref/(np.linalg.norm(u)*np.linalg.norm(ref))
  res[tag+'_proj']=u@ref/(ref@ref)
 add('bj',np.linalg.solve(D,f.reshape(-1,3,1)).ravel())
 e=a['edges'];graph=MeshGraph.build(t.cat([e,e.flip(0)],1),n)
 hist=History(*a['hist']);mask=t.zeros(n,dtype=t.bool)
 def pred(g):return net(gradient=-g[None],history=hist,pinned=mask,graph=graph)[0][0].numpy().astype(float).ravel()
 for tag,net in nets.items():
  x=pred(b)
  if tag=='old':
   y=d['fb'].ravel()
   res['replay']=np.linalg.norm(x-y)/np.linalg.norm(y)
   assert res['replay']<1e-4,res['replay']
  h=t.from_numpy(f.reshape(n,3)).float()
  add(tag,(pred(b+.01*h)-pred(b-.01*h))/.02)
 return res
if __name__=='__main__':
 jobs=[(k,j) for k in range(650,1201,50) for j in [1,5,15]]
 jobs.sort(key=lambda q:q[0]%50)
 with Pool(6) as pool,open('friction130_small.csv','w',buffering=1) as h:
  for i,z in enumerate(pool.imap(run,jobs)):
   if not i:wr=csv.DictWriter(h,fieldnames=z);wr.writeheader();print(z)
   wr.writerow(z)
   if i%36==35:print(i+1)
