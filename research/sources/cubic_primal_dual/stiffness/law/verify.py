import numpy as np
def law(y,w,b):
 z=y*y
 if w==0:return z,2*y
 p=w*(z-1)
 return z+np.where(z<2,b/w*(1-np.cos(p)),0.),2*y*np.where(z<2,1+b*np.sin(p),1.)
def prox(u,w,b,s):
 lo=0*u;hi=np.maximum(u,0)
 for _ in range(65):
  v=(lo+hi)*.5
  left=v+s*law(v,w,b)[0]<u
  lo=np.where(left,v,lo)
  hi=np.where(left,hi,v)
 f,k=law(.5*(lo+hi),w,b)
 return f,k/(1+s*k)
rng=np.random.default_rng(317)
y=rng.uniform(.01,np.sqrt(2)-.001,20000)
s=10**rng.uniform(-3,2,len(y))
for m in [1,2,4,8]:
 for b in [-.3,.3]:
  w=2*np.pi*m
  u=y+s*law(y,w,b)[0]
  eps=1e-7
  f,k=prox(u,w,b,s)
  fd=(prox(u+eps,w,b,s)[0]-prox(u-eps,w,b,s)[0])/(2*eps)
  assert (k>0).all()
  err=np.linalg.norm(fd-k)/np.linalg.norm(k)
  assert err<1e-6
  f0,k0=prox(1+s,w,b,s)
  np.testing.assert_allclose(f0,1,atol=1e-12)
  np.testing.assert_allclose(k0,2/(1+2*s),atol=1e-12)
  kp=(prox(1+s+eps,w,b,s)[1]-prox(1+s-eps,w,b,s)[1])/(2*eps)
  ref=2*(1+2*b*w)/(1+2*s)**3
  errp=np.linalg.norm(kp-ref)/np.linalg.norm(ref)
  assert errp<1e-6
  print(m,b,'FD',err,errp)
