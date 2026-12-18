import pandas as pd,numpy as np
from pathlib import Path
data={};out=[];pred=[]
for file in sorted(Path('.').glob('drift_*.npz')):
 _,s,ck=file.stem.split('_')
 x=np.load(file);v=x['features'];data[ck,s]=v
 print(ck,s,'restore max',v[:,-1].max())
 if ck=='500000':continue
 a=x['updates']
 for gap in [1,10,100]:
  idx=(a[:,1]==gap)&(a[:,0]>gap+1)
  if ck=='0':idx&=(a[:,0]>100)
  u=a[idx]
  out.append([ck,s,gap,len(u),np.median(u[:,2]),*np.quantile(u[:,3]*100,[.5,.9]),*np.quantile(np.abs(u[:,4]-1)*100,[.5,.9])])
a=pd.DataFrame(out,columns='ck src steps count cos change_med change_p90 zamp_med zamp_p90'.split());print(a.round(5).to_string(index=False));a.to_csv('drift.csv',index=False)
def auc(s,b):
 b=b>0
 ranks=pd.Series(s).rank().values
 return (ranks[b].sum()-b.sum()*(b.sum()+1)/2)/b.sum()/(~b).sum()
for (ck,s),v in data.items():
 other='four' if s=='two' else 'two'
 if (ck,other) not in data:continue
 start=800 if ck=='0' else 0
 t=data[ck,other][start:];v=v[start:]
 for w in [96,108,111,117]:
  x=v[:,:w].astype(float);y=t[:,:w].astype(float)
  mx=x.mean(axis=0);sx=x.std(axis=0).clip(1e-6)
  x=(x-mx)/sx;y=(y-mx)/sx
  a=np.sign(v[:,119]);b=np.sign(t[:,119])
  # Same L2 coefficient and standardization on each training split
  p=np.linalg.solve(x.T@x+np.eye(w)*len(x)*.01,x.T@(a-a.mean()))
  pred.append([ck,s,other,w,auc(y@p,b),((y@p+a.mean()>0)==(b>0)).mean()])
b=pd.DataFrame(pred,columns='ck train test width auc acc'.split());b.to_csv('linear_readout.csv',index=False)
if len(b): print(b.pivot(index=['ck','test'],columns='width',values='auc').round(4))
