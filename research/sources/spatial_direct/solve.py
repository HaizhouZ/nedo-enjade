from pathlib import Path
import numpy as np, scipy.sparse as sp, ctypes as ct, sys, time
sys.path.insert(0,'../rotation_spectrum')
from spectrum import ptr,mkl
def solve(A,b):
 t=sp.triu(A,format='csr');t.sort_indices()
 n=A.shape[0]
 ia=np.ascontiguousarray(t.indptr+1,dtype=np.int32);ja=np.ascontiguousarray(t.indices+1,dtype=np.int32)
 a=np.ascontiguousarray(t.data,dtype=np.float64)
 pt=np.zeros(64,dtype=np.int64);ip=np.zeros(64,dtype=np.int32);err=np.zeros(1,dtype=np.int32)
 perm=np.zeros(n,dtype=np.int32);x=np.zeros(n)
 mkl.pardisoinit(ptr(pt),ptr(2),ptr(ip))
 ip[7]=3
 def call(phase):
  mkl.pardiso(*map(ptr,[pt,1,1,2,phase,n,a,ia,ja,perm,1,ip,0,b,x,err]))
  assert err[0]==0,(phase,err)
 call(13);call(-1)
 return x
def run(file):
 out=Path('sol_'+file.name)
 if out.exists():return
 d=np.load(file);n=len(d['mass'])
 cnt=np.bincount(d['row'],minlength=n)
 H=sp.bsr_matrix((d['blocks'].astype(float),d['col'],np.r_[0,cnt.cumsum()]),shape=(n*3,n*3)).tocsr()
 H+=sp.bsr_matrix((d['diag'].astype(float),np.arange(n),np.arange(n+1)),shape=H.shape).tocsr()
 hr=d['hr'].ravel().astype(float)
 err=np.linalg.norm(H@d['r'].ravel()-hr)/np.linalg.norm(hr)
 assert err<1e-4,err
 b=d['rhs'].ravel().astype(float)
 A=(H+H.T)*.5
 x=solve(A,b.copy())
 rel=np.linalg.norm(H@x-b)/np.linalg.norm(b)
 # Iterative refinement against the original float32 matrix values, accumulated in double.
 if rel>1e-8:
  x+=solve(A,b-H@x)
  rel=np.linalg.norm(H@x-b)/np.linalg.norm(b)
 assert rel<1.e-7,rel
 np.savez(out,exact=x.reshape(-1,3),err=err,rel=rel,pcg_res=np.linalg.norm(hr-b)/np.linalg.norm(b))
if __name__=='__main__':
 offset,total=map(int,sys.argv[1:3])
 for i,(k,j) in enumerate([(k,j) for k in range(605,1201,5) for j in [1,5,15]][offset::total]):
  p=Path('fb_%04d_%02d.npz'%(k,j))
  for _ in range(450):
   if p.exists():break
   time.sleep(.2)
  run(p)
  if i%10==0:print(i,p,flush=True)
