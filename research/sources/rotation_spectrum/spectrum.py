import numpy as np, scipy.sparse as sp, ctypes as ct, sys, os
from pathlib import Path
mkl=ct.CDLL(str(Path.home()/'miniconda3/lib/libmkl_rt.so'))
def ptr(v):
 if isinstance(v,np.ndarray):return ct.c_void_p(v.ctypes.data)
 return ct.byref(ct.c_int(int(v)))
def inertia(A):
 # Real symmetric indefinite LDL^T factorization. Count signed pivots of H - rho M.
 t=sp.triu(A,format='csr');t.sort_indices()
 n=A.shape[0]
 ia=np.ascontiguousarray(t.indptr+1,dtype=np.int32);ja=np.ascontiguousarray(t.indices+1,dtype=np.int32)
 a=np.ascontiguousarray(t.data,dtype=np.float64)
 pt=np.zeros(64,dtype=np.int64);ip=np.zeros(64,dtype=np.int32);err=np.zeros(1,dtype=np.int32)
 perm=np.zeros(n,dtype=np.int32);b=np.zeros(n);x=b.copy()
 mkl.pardisoinit(ptr(pt),ptr(-2),ptr(ip))
 ip[9]=13
 def call(phase):
  mkl.pardiso(*map(ptr,[pt,1,1,-2,phase,n,a,ia,ja,perm,1,ip,0,b,x,err]))
  assert err[0]==0,(phase,err)
 call(12)
 pos,neg,pert=map(int,ip[[21,22,13]])
 call(-1)
 assert pos+neg==n
 return neg,pert
def load(path):
 d=np.load(path)
 n=len(d['mass']);j=np.arange(n)
 row=np.r_[d['row'],j];col=np.r_[d['col'],j];block=np.concatenate([d['blocks'],d['diag']])
 a=np.arange(3)
 H=sp.coo_matrix((block.ravel(),((3*row[:,None,None]+a[None,:,None]+0*a).ravel(),(3*col[:,None,None]+a+0*a[:,None]).ravel())),shape=(3*n,3*n)).tocsr()
 H.eliminate_zeros()
 r=d['r'].ravel();m=d['mass'].repeat(3)*90000
 rel=np.linalg.norm(H@r-d['hr'].ravel())/np.linalg.norm(d['hr'])
 asym=sp.linalg.norm(H-H.T)/sp.linalg.norm(H)
 assert rel<1.e-4 and asym<1.e-5,(rel,asym)
 H=(H+H.T)*.5
 D=sp.diags(1/np.sqrt(m));A=D@H@D
 u=r*np.sqrt(m);u=u/np.linalg.norm(u)
 return A,u,rel,asym
if __name__=='__main__':
 rng=np.random.default_rng(317);t=rng.normal(size=(100,100));t=t+t.T
 assert inertia(sp.csr_matrix(t))[0]==np.sum(np.linalg.eigvalsh(t)<0)
 print('file,ratio,below,percentile,perturbed,relative_error,asymmetry,cosine,mean')
 for path in sys.argv[1:]:
  A,u,rel,asym=load(path)
  v=A@u;q=u@v;n=len(u)
  k,p=inertia(A-sp.eye(n)*q)
  print(','.join(map(str,[path,q,k,k*100/n,p,rel,asym,q/np.linalg.norm(v),A.diagonal().mean()])),flush=True)
