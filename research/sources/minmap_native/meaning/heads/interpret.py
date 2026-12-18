import numpy as np,pandas as pd
from pathlib import Path
out=Path(__file__).resolve().parent
r=[]
for f in sorted(out.glob('jac_?500.npz')):
 name=f.stem[-4:]
 x=np.load(f)
 J=x['jac'].reshape(60,15,256,2,3,3,3).transpose(0,1,2,3,5,4,6)
 obs=x['obs'].reshape(60,15,256,12)
 for part,sl in [('all',slice(1,None)),('early',slice(1,5)),('late',slice(5,None))]:
  for k,key in enumerate(['g','p','u']):
   a,b=J[:,sl,:,:,k].transpose(3,0,1,2,4,5)
   for place,y in [('center',a),('near',b),('sum',a+b),('diff',a-b)]:
    diag=y.diagonal(axis1=-2,axis2=-1)
    val=diag.mean(-1)
    r.append([name,part,key,place,np.median(val),np.mean(val>0),np.mean(diag>0),np.median(diag[...,2]),np.median(np.linalg.norm(y,axis=(-1,-2))/3**.5),np.median((np.sum(diag**2,-1)/(1.e-20+(y*y).sum((-1,-2)))))])
d=pd.DataFrame(r,columns='model part field place trace_over_3 positive_trace positive_axis z_median frobenius diag_power'.split())
d.to_csv(out/'local.csv',index=False)
print(d[d.part=='all'].pivot(index=['model','field'],columns='place',values='trace_over_3').round(3).to_string())
print(d[(d.part=='all') & d.place.isin(['center','near'])].round(3).to_string(index=False))
r=[]
for name in ['M','N']:
 q=pd.read_csv(out.parents[1]/'scales'/f'persist_{name}.csv')
 for step in [5,10,15]:
  b=q[q.j==step].pivot(index='frame',columns=['pulse','factor'],values='scalez')
  for k in [2,3]:
   z=np.log(b[k,1.2]/b[k,.8])/np.log(1.5)
   r.append([name,k,step,np.exp(np.median(z)*np.log(1.5)),np.median(z),np.median(abs(z)),sum(abs(z)<1),np.median(abs(np.log(b[0,1.]/b[0,1.00000001])/np.log(1.5)))])
e=pd.DataFrame(r,columns='model pulse step ratio elasticity abs_elasticity attenuated repeat'.split())
print(e.round(4).to_string(index=False))
e.to_csv(out/'memory.csv',index=False)
