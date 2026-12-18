import numpy as np,pandas as pd
from pathlib import Path
rows=[]
for f in Path('eval').glob('compare_a_500000_*.csv'):
 for a,x in pd.read_csv(f).groupby('a'):
  s={t:x.pivot(index='frame',columns='j',values=t) for t in ['R','K','rhs','diff']}
  r=s['R']
  if not {5,10,15,30,100,200}<=set(r.columns):continue
  k=s['K'].reindex(columns=[5,10,15]).median()
  row={'a':int(a),'n':r[200].count(),'K':np.exp(np.log(k).mean()),'K5':k[5],'K10':k[10],'K15':k[15]}
  for j in (5,10,15,30,100,200):row['R'+str(j)]=r[j].median()
  for i,j in [(5,15),(15,30),(100,200)]:row[f'q{i}_{j}']=100*(1-((r[j]/r[i])**(1/(j-i))).median())
  for j in (5,15,200):row['rhs'+str(j)]=s['rhs'][j].median();row['diff'+str(j)]=s['diff'][j].median()
  rows.append(row)
d=pd.DataFrame(rows).sort_values('a')
print(d.round(3).to_string(index=False))
d.to_csv('eval/compare_a_summary.csv',index=False)
