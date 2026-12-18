import numpy as np,pandas as pd
from pathlib import Path
D=Path(__file__).resolve().parent
s=D.parents[3]/'nedo-cubic-capacity/contraction'
allrows=[];frames=[];summary=[]
for tag,f in [('cubic',s/'w96d1_extended.csv'),('hard',s/'hard_w96d1_extended.csv'),('prox',D/'prox.csv'),('fb',D/'fb.csv')]:
 a=pd.read_csv(f).pivot(index='frame',columns='outer',values='rms_N').loc[615:1195:1]
 a=a.loc[np.arange(615,1201,20)]*1e3
 assert a.shape==(30,201) and np.isfinite(a.values).all()
 print(tag,a[[0,5,15,30,50,100,150,200]].median().round(5).tolist())
 table=pd.DataFrame(dict(model=tag,j=a.columns,median=a.median(),p10=a.quantile(.1),p90=a.quantile(.9)))
 summary.append(table)
 for i,j in [(5,15),(15,30),(30,50),(50,100),(100,150),(150,200),(100,200)]:
  q=(a[j]/a[i])**(1/(j-i))
  b=a.loc[:,i:j].values
  t=np.arange(j-i+1);t=t-t.mean()
  fit=np.exp(np.log(b)@t/(t@t))
  allrows.append([tag,i,j,q.median(),q.quantile(.1),q.quantile(.9),np.median(fit),int((q>=1).sum()),np.mean(np.diff(b,axis=1)>0)])
  for frame,v,o in zip(a.index,q,fit):frames.append((tag,i,j,frame,v,o))
rates=pd.DataFrame(allrows,columns='model start end q p10 p90 logfit n_worse share_increases'.split())
rates.to_csv(D/'summary.csv',index=False)
pd.concat(summary).to_csv(D/'trace.csv',index=False)
r=pd.DataFrame(frames,columns='model start end frame q fit'.split())
r.to_csv(D/'paired.csv',index=False)
print(rates.round(4).to_string(index=False))
for tag,b in r.groupby('model'):
 d=b[b.start!=100].pivot(index='frame',columns='start',values='q')
 print(tag,'slower late',(d[150]>d[15]).sum(),(d[150]>d[50]).sum())
