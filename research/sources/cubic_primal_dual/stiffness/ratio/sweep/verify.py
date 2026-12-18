import pandas as pd, numpy as np
from pathlib import Path
D=Path(__file__).resolve().parent
rows=[];vals={}
for t,ms in [('cubic',[.25,1,4,16]),('hard',[.25,1,4,16]),('fb',[.25,1,4]),('prox',[1,1024])]:
 for m in ms:
  for r in range(3):
   a=pd.read_csv(D/f'{t}_{m:g}_{r}.csv')
   b=a.pivot(index='frame',columns='j',values='res')
   assert b.shape==(30,16) and b.notna().all().all()
   vals[t,m,r]=b
   rows.append([t,m,r,b[3].median(),b[15].median(),b[15].quantile(.9),a[a.j==15].K_rms.median(),(b[15]>b[10]).sum()])
for r in range(3):
 x=vals['prox',1024,r][15];y=vals['fb',1,r][15]
 print('matched K, prox wins',r,(x<y).sum(),'ratio',np.median(x/y))
rs=pd.DataFrame(rows,columns=['model','m','repeat','R3','R15','p90','K15','n_up10_15'])
rs.to_csv(D/'repeat.csv',index=False)
print(rs.groupby(['model','m'])[['R15','p90','K15','n_up10_15']].agg(['min','max']).round(2).to_string())
