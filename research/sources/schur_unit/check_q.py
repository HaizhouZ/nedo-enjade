import torch as t, numpy as np, scipy.sparse as sp
from objective import quadratic
for frame in [650,900,1200]:
 for it in [1,5,15]:
  d=np.load(f'../spatial_direct/fb_{frame:04d}_{it:02d}.npz'); n=len(d['mass'])
  H=sp.bsr_matrix((d['blocks'].astype(float),d['col'],np.r_[0,np.bincount(d['row'],minlength=n).cumsum()]),shape=(3*n,3*n)).tocsr()
  H+=sp.bsr_matrix((d['diag'].astype(float),np.arange(n),np.arange(n+1)),shape=H.shape).tocsr()
  x=d['fb'].astype(float).flatten();v=d['r'].astype(float).flatten();b=d['rhs'].astype(float).flatten()
  cv=lambda a:t.from_numpy(a.reshape(1,n,3))
  q,g,_,_=quadratic(cv(x),cv(H@x),cv(b))
  Q=lambda y:(.5*(H@y)-b)@y
  h=1.e-4
  fd=(Q(x+h*v)-Q(x-h*v))/(2*h)
  assert abs(q.item()-Q(x))<1.e-10
  reverse=g.numpy().ravel()@v
  error=abs(reverse-fd)/max(1e-15,abs(fd))
  action=np.linalg.norm(H@v-d['hr'].ravel())/np.linalg.norm(H@v)
  print(frame,it,error,action)
  assert error<2.e-5 and action<1.e-4
