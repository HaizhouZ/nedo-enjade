import numpy as np,pandas as pd
from pathlib import Path
m=pd.read_csv('both_F.csv').query('step<=300')
j=m.j.values
vs=[];qs=[]
for f in sorted(Path('.').glob('sign_default_*.npz')):
 v=np.load(f)
 ck,k=f.stem.split('_')[-2:]
 a,b,w=v['trace'].transpose(2,0,1,3).reshape(3,-1,3).astype(float)
 if k[0]=='C':a,b=b,a
 z,x=a[:,2],b[:,2]
 F=z/np.maximum(np.linalg.norm(a,axis=1),1e-30)
 C=x/np.maximum(np.linalg.norm(b,axis=1),1e-30)
 t=pd.read_csv(f.with_suffix('.csv')).query('step>=50')
 assert len(t)==11
 vs.append(dict(ck=ck,arm=k,end=v['gain'].mean(),med=np.median(v['gain']),avg=t.gain.mean(),pF=(z>0).mean(),pC=(x>0).mean(),flip=(z*x<0).mean(),gF=F.mean(),gC=C.mean(),signpart=np.mean(np.where(z*x<0,F-C,0.)),magpart=np.mean(np.where(z*x>=0,F-C,0.))))
 for low,high in [(1,2),(3,5),(6,10),(11,20),(21,30)]:
  s=(j>=low)&(j<=high)
  qs.append(dict(ck=ck,arm=k,lo=low,n=s.sum(),pF=np.mean(z[s]>0),pC=np.mean(x[s]>0),flip=np.mean(z[s]*x[s]<0),gF=F[s].mean(),gC=C[s].mean()))
r=pd.DataFrame(vs);q=pd.DataFrame(qs)
print(r.round(4).to_string(index=False))
print(q.groupby('lo').mean(numeric_only=True).round(4))
print(r[['pF','pC','flip','gF','gC','signpart','magpart']].mean())
r.to_csv('sign_report.csv',index=False);q.to_csv('rounds.csv',index=False)
