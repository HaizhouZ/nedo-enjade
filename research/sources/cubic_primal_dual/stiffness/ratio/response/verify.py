from check import data,paired,law
import numpy as np
x=data()
y=paired(x)
z=y[y.persistent&(y.pA>y.pB)&(y.pB>1e-10)&(y.pA<1e-4-1e-10)].copy()
strict=(z.wA==1)&(z.wB==1)&(z.projA>.99999)&(z.projB>.99999)
z['flat_unit']=strict
for j in ['A','B']:
 p,l,q,w=z[['p'+j,'l'+j,'q'+j,'w'+j]].values.T
 def converge(pp):
  # Unweighted local FB equation at fixed geometry/compliance.
  lam=l.copy()
  for _ in range(128):
   lam=law(pp,lam,q,1.)[0]
  return lam
 eps=1e-10
 keq=(converge(p+eps)-converge(p-eps))/(2*eps)
 z['converged'+j]=keq
 print(j,'max errors fd at fixed input and converged',np.max(abs(z['der'+j]-z['fd'+j])),np.max(abs(keq*q-1)))
 print(j,'max penetration, hard count, negative slopes',p.max(),z['hard'+j].sum(),(z['der'+j]<0).sum())
 print('k fixed lambda=0 vs balanced',np.median(law(p,0*l,q,1)[1]),np.median(law(p,p/q,q,1)[1]))
 assert np.max(abs(keq*q-1))<1e-5
z.to_csv('same_contact.csv',index=False)
print(z.groupby('frame').size())
for name,row in [('all points',y),('active endpoints',y[y.common]),('persistent',y[y.persistent]),('positive less depth',z),('flat',z[strict])]:
 print(name,len(row),row.frame.nunique(),(row.KB>row.KA).sum(),(row.derB>row.derA).sum(),(row.lB>row.lA).sum())
print('fraction of increase by turnover',1-(y[y.common].projectB.sum()-y[y.common].projectA.sum())/(y.projectB.sum()-y.projectA.sum()))
print('equilibrium errors',np.max(abs(z.convergedB-z.kEqB)))
