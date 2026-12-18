import numpy as np,pandas as pd
s=np.load('directed.npz')
a=s['hard'];b=s['rest']
rows=[]
for k in ['scale','output']:
 v=s[k].copy()
 if k=='scale':v[:5]=np.load('direct_actual.npy')
 y=v[:,a].mean(1);x=v[:,b].mean(1)
 t=pd.DataFrame(dict(label=s['labels'],hard=y,easy=x,diff=y-x,both=(y>0)&(x<0),hard_pos=(v[:,a]>0).sum(1),easy_neg=(v[:,b]<0).sum(1)))
 t['kind']=k
 rows.append(t)
 print(t.head(5).round(3))
 print(t.groupby('label').agg({'hard':'median','easy':'median','diff':'median','both':'sum'}))
pd.concat(rows).to_csv('directed.csv',index=False)
