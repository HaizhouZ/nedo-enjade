import numpy as np,pandas as pd
frame,j,t,p,inc,rho,w,force,K,damp,ns=np.load('fb_late.npy').astype(np.float64).T
assert damp.max()==0
width=1e-4
def fb(p):
 c=rho*100
 shift=np.minimum(width,rho*inc)
 g=-p+shift
 y=c*inc
 rad=np.hypot(g,y)
 a=1-g/rad
 b=c*(1-y/rad)
 phi=rad-g-y
 d=1.01*b+rho*a*a
 low=phi-d*(width/rho-inc)-a*(width-shift)<0
 den=np.where(low,d+rho*a,d)
 return w*(inc+(phi+np.where(low,a*(rho*inc-shift),-a*(width-shift)))/den),w*a/den
def cubic(p,a):
 u=(p+rho*inc).clip(min=0)
 r=np.sqrt(1+4*a*rho*u)
 return w*a*(2*u/(1+r))**2,w*(1-1/r)/rho
f,k=fb(p)
for i in [0,1,5,15]:
 idx=j==i
 for A,B in [(f,force),(k,K)]:
  print(i,np.linalg.norm((A-B)[idx])/np.linalg.norm(B[idx]),np.quantile(abs(A-B)[idx]/np.maximum(abs(B[idx]),1.e-6),[.5,.95,.99]))
res=[]
for key,a in [('fb',0),('cubic',5e5),('sphere',4532028),('cloth',9318470)]:
 law=fb if not a else lambda p:cubic(p,a)
 ff,kk=law(p)
 eps=0.5e-6
 dk=(law(p+eps)[0]-law(p-eps)[0])/(2*eps)
 x=pd.DataFrame(dict(frame=frame,j=j,t=t,k=kk,slope=abs(dk),neg=dk<0,load=ff))
 gb=x.groupby(['frame','j','t'])
 z=gb.median().assign(neg=gb.neg.mean(),p90=gb.slope.quantile(.9),count=gb.size()).reset_index()
 z['name']=key;res.append(z)
r=pd.concat(res)
r.to_csv('frozen.csv',index=False)
print(r[r.j.isin([0,15])].groupby(['t','j','name'])[['k','slope','p90','neg','count']].median().round(3))
