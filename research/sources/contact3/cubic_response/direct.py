import numpy as np,scipy.sparse as sp,sys,time,csv
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0,'../spatial_direct')
from solve import solve
root=Path('cubic_response')
m=np.load(root/'mesh.npz');F,B,mass=m['F'],m['B'],m['mass']
n=len(mass)
def pairs(idx):
 return (idx[:,:,None]*n+idx[:,None,:]).ravel()
def blocks(H,l):
 return H.reshape(-1,l,3,l,3).transpose(0,1,3,2,4).reshape(-1,9)
keys,idx=np.unique(np.concatenate([np.arange(n)*(n+1),pairs(F),pairs(B)]),return_inverse=True)
def matrix(k,v):
 return sp.bsr_matrix((v.reshape(-1,3,3),k%n,np.r_[0,np.bincount(k//n,minlength=n).cumsum()]),shape=(n*3,n*3)).tocsr()
def run(arg):
 k,j=arg;path=root/'tmp'/f'{k}_{j}.npz'
 for _ in range(600):
  if path.exists():break
  time.sleep(.2)
 d=np.load(path)
 v=np.concatenate([d['A'].reshape(-1,9),blocks(d['H'],3),blocks(d['G'],4)])
 D=np.stack([np.bincount(idx,weights=c) for c in v.T],1)
 H=matrix(keys,D)
 ix=d['ix'];assert ix.min()>=0 and ix.max()<n
 p,i=np.unique(pairs(ix),return_inverse=True)
 H+=matrix(p,np.stack([np.bincount(i,weights=c) for c in blocks(d['C'],4).T],1))
 H=(H+H.T)*.5
 f=d['f'].astype(float).ravel();ref=solve(H,f.copy());err=np.linalg.norm(H@ref-f)/np.linalg.norm(f)
 assert err<1e-6,err
 w=(np.cross([0.,1.,0.],d['x'])*mass[:,None]).ravel()
 res=dict(frame=k,outer=j,count=len(ix),err=err,exact=w@ref,work=f@ref,load=float(d['load']))
 def add(tag,u):
  res[tag+'_rot']=w@u;res[tag+'_work']=f@u;res[tag+'_cos']=u@ref/(np.linalg.norm(u)*np.linalg.norm(ref))
 z=H.tobsr(blocksize=(3,3));D=z.data[z.indices==np.repeat(np.arange(n),np.diff(z.indptr))]
 add('bj',np.linalg.solve(D,f.reshape(-1,3,1)).ravel())
 for t in ('d5','d8'):add(t,d[t].astype(float).ravel())
 return res
if __name__=='__main__':
 with Pool(6) as pool,open(root/'response.csv','w',buffering=1) as out:
  for i,row in enumerate(pool.imap(run,[(k,j) for k in range(605,1201,5) for j in (1,5,15)])):
   if not i:wr=csv.DictWriter(out,row.keys());wr.writeheader();print(row)
   wr.writerow(row)
   if i%30==29:print(i+1,flush=True)
