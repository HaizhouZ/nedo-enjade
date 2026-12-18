from pathlib import Path
import numpy as np
d=Path(__file__).resolve().parent
f,t,p,inc,rho,weight,load,k,damp,ns=np.load(d/'initial.npy').T
assert inc.max()==0 and damp.max()==0
for flag,name in [(1,'sphere'),(0,'cloth')]:
 mask=(t==flag)&(f%20==5)
 lo=0;hi=1e10
 groups=[np.flatnonzero(mask&(f==j)) for j in range(605,1200,20)]
 def med(k):return np.median([np.median(k[ii]) for ii in groups])
 ref=med(k)
 for _ in range(40):
  a=(lo+hi)/2
  pred=weight*(1-1/np.sqrt(1+4*rho*a*p))/rho
  if med(pred)>ref:hi=a
  else:lo=a
 print(name,ref,a,med(pred))
 (d/f'{name}.txt').write_text(str(round(a)))
