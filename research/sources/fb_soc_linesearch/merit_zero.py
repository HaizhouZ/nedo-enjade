from pathlib import Path
import numpy as np, scipy.sparse as sp, ctypes as ct, sys, time
sys.path.insert(0,'../rotation_spectrum')
from spectrum import ptr,mkl
def solve(A,b,typ=2):
 t=sp.triu(A,format='csr') if typ==2 else A.tocsr();t.sort_indices()
 n=A.shape[0]
 ia=np.ascontiguousarray(t.indptr+1,dtype=np.int32);ja=np.ascontiguousarray(t.indices+1,dtype=np.int32)
 a=np.ascontiguousarray(t.data,dtype=np.float64)
 pt=np.zeros(64,dtype=np.int64);ip=np.zeros(64,dtype=np.int32);err=np.zeros(1,dtype=np.int32)
 perm=np.zeros(n,dtype=np.int32);x=np.zeros(n)
 mkl.pardisoinit(ptr(pt),ptr(typ),ptr(ip))
 ip[7]=3
 def call(phase):
  mkl.pardiso(*map(ptr,[pt,1,1,typ,phase,n,a,ia,ja,perm,1,ip,0,b,x,err]))
  assert err[0]==0,(phase,err)
 call(13);call(-1)
 return x
import csv
mass=np.load('rollout/PCG5x8_settled.npz')['mass'].astype(float)
def one(k,j):
 d=np.load(f'energy/{k}_{j}.npz')
 n=len(mass);N=3*n
 a,b=d['pairs'].T
 keep=(a<n)&(b<n)
 a,b=a[keep],b[keep];h=d['blocks'][keep].astype(float)
 off=a!=b
 row=np.r_[a,b[off]];col=np.r_[b,a[off]];v=np.concatenate((h,h[off].transpose(0,2,1)))
 order=row.argsort()
 A=sp.bsr_matrix((v[order],col[order],np.r_[0,np.bincount(row,minlength=n).cumsum()]),shape=(N,N)).tocsr()+sp.diags(mass.repeat(3)*90000)
 A=(A+A.T)*.5
 norm=np.linalg.norm
 mv=norm(A@d['probe'].ravel()-d['action'].ravel())/norm(d['action'])
 diag=norm(A.diagonal()-d['diag'].ravel())/norm(d['diag'])
 assert max(mv,diag)<1e-5,(mv,diag)
 r=d['rhs'].astype(float).ravel();b=d['cond'].astype(float).ravel()
 y=solve(A,r.copy());err=norm(A@y-r)/norm(r)
 full=.5*r@y
 train,dyn,fb=d['stats'].astype(float)
 assert np.isclose(.5*r@(r/d['diag'].ravel()),dyn,rtol=1.e-5)
 K=d['K'].astype(float);m=len(K)
 ids=d['ids'];wt=d['wt'].astype(float)
 q,c=np.where((ids>=0)&(ids<n)&(wt!=0))
 J=sp.csr_matrix((wt[q,c],(q,ids[q,c])),shape=(m,n))
 J=sp.kron(J,sp.eye(3),format='csr')
 C=sp.bsr_matrix((K,np.arange(m),np.arange(m+1)),shape=(m*3,m*3))
 S=A+J.T@C@J
 S.eliminate_zeros()
 x=solve(S,b.copy(),11)
 rel=norm(S@x-b)/norm(b)
 assert max(err,rel)<1e-7,(err,rel)
 u=d['pos'].astype(float);rot=np.c_[-u[:,1],u[:,0],np.zeros(n)].ravel()
 result=dict(frame=k,outer=j,train_J=train,diag_J=dyn,soc_J=fb,bulk_gap_J=full,full_bulk_merit_J=full+fb,rotation_lower_bound_J=.5*(rot@r)**2/(rot@(A@rot)),coupled_rms_mm=1e3*norm(x)/np.sqrt(n),coupled_bulk_norm_half_sq_J=.5*x@(A@x),coupled_work_half_J=.5*x@b,bulk_rel=err,schur_rel=rel,action_rel=mv,diag_rel=diag)

 for t in (0,1,15):
  e=np.load(f'energy/{k}_{t}.npz')
  g=e['rhs'].astype(float).ravel();f=e['cond'].astype(float).ravel()
  result[f'rms{t}']=norm(g)/np.sqrt(n)
  result[f'cond{t}']=norm(f)/np.sqrt(n)
  result[f'fixed_diag{t}']=.5*g@(g/A.diagonal())+e['stats'][2]
  result[f'fixed_full{t}']=.5*g@solve(A,g.copy())+e['stats'][2] if t else full+fb
 return result
if __name__=='__main__':
 offset=int(sys.argv[1])
 with open(f'energy/zero{offset}.csv','w') as out:
  for i,k in enumerate(list(range(605,1201,10))[offset::4]):
   v=one(k,0)
   if not i:w=csv.DictWriter(out,fieldnames=list(v));w.writeheader()
   w.writerow(v);out.flush()
