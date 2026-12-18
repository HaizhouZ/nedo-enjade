from pathlib import Path
import numpy as np
import pandas as pd
d=Path(__file__).resolve().parent
def get(label,name):
 z=np.load(d/f'packets_{label}_{name}.npz')
 count=z['counts']
 row=z['rows']
 sample=np.repeat(np.arange(len(count)),count)
 idx=np.lexsort((row[:,1],row[:,0],sample))
 return z['g'].reshape(-1,4,3),sample,row[idx].astype(float),z['j']
def F(x,lam,case='native'):
 _,_,p,_,c,inv,w,episode,eta,*_=x.T
 if case=='hard':w=w*0
 rho=inv*c
 shift=np.minimum(w,rho*lam)
 gap=shift-p
 v=c*lam
 R=np.hypot(gap,v)
 with np.errstate(all='ignore'):
  a=np.where(R>0,1-gap/R,0.)
  b=np.where(R>0,c*(1-v/R),c)
  phi=R-gap-v
  den=(1+inv)*b+inv*c*a*a
  low=(phi-den*(w/rho-lam)-a*(w-shift)<0)&(w>0)
  phi+=np.where(low,a*(shift-rho*lam),-a*(w-shift))
  den+=np.where(low,a*rho,0.)
  load=np.where(c>0,lam+phi/den,0.)
 if case=='clip':load=load.clip(0)
 return (load+np.where(load>0,eta,0.))*episode
def C(x,lam):
 _,_,p,_,c,inv,w,episode,eta,*_=x.T
 u=(p+np.sqrt(lam/5.e5)).clip(min=0.)
 return np.where(c>0,5.e5*u*u+np.where(u>0,eta,0),0)*episode
def setup(label):
 g,s,x,j=get(label,'F')
 G,t,y,J=get(label,'C')
 print('size',label,s.shape,t.shape,len(g),np.array_equal(s,t))
 assert np.array_equal(s,t) and np.array_equal(j,J) and np.array_equal(x[:,:2],y[:,:2])
 print('difference',np.max(abs(x-y),axis=0))
 assert np.array_equal(g[:,2],G[:,2])
 def sumv(vec):
  return -np.stack([np.bincount(s,vec*col,minlength=len(g)) for col in x[:,10:].T],1)
 mesh=x[:,0]>=0
 def normal(a):
  n,tr,b,full=a.transpose(1,0,2)
  return n+(full-b-n-tr)*np.array([0,0,1])
 a,b=normal(g),normal(G)
 for A,l,h,r in [(x,F,g,a),(y,C,G,b)]:
  calc=l(A,A[:,3])
  err=calc-A[:,9]
  mv=sumv(calc)-r
  print('errors',np.linalg.norm(err[mesh])/np.linalg.norm(A[mesh,9]),np.quantile(abs(err[mesh]),[.5,.95,.999,1]),np.linalg.norm(mv)/np.linalg.norm(r),np.quantile(abs(mv[:,2])/(np.linalg.norm(h[:,3],axis=1)+1e-30),[.5,.99,1]))
 print('data',np.quantile(x[:,2:10],[0,.5,1],axis=0))
 return s,x,y,j,g[:,3],G[:,3],sumv,a,b
if __name__=='__main__':
 for label in ['FFF','CCC']:setup(label)
