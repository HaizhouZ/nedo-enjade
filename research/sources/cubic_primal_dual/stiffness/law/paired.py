from pathlib import Path
import pandas as pd,numpy as np
z=pd.read_csv('repeat_laws.csv')
print(z.query('step==1').groupby(['m','beta'])[['dk','df']].median().round(5))
rows=[]
for p in ['','repeat_']:
 x=pd.read_csv(p+'laws.csv')
 assert x.start_diff.max()==0
 for j in [2,4,8,16]:
  f=x.query('step==@j').pivot(index='frame',columns='seq',values='applied')
  for offset in [0,1,2]:
   a=(f[1]+f[2])*.5 if not offset else f[offset]
   b=(f[7]+f[8])*.5 if not offset else f[6+offset]
   d=(b/a-1)*100
   rows.append(dict(run=p or 'first',step=j,sign=['average','negative','positive'][offset],change=d.median(),count=(d>0).sum(),p10=d.quantile(.1),p90=d.quantile(.9)))
t=pd.DataFrame(rows);print(t.query('sign=="average"').round(3));t.to_csv('paired.csv',index=False)
