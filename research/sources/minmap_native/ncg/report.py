from pathlib import Path
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parent
rows=[]
for name in ['sd','pr','diag','dpr','net','cal','netpr','restart','drestart','pcg10','pcg20']:
 if name.startswith('pcg'):
  g=root.parent/'speed'/('times_'+name[3:]+'.csv')
  a=pd.read_csv(g).groupby('frame').mean()
  rows.append([name,60,a.ms15.median(),a.R15.median(),a.R15.quantile(.9),a.R15.max(),(a.R15>100).sum(),np.nan,np.nan,np.nan,np.nan,np.nan])
  continue
 if not (root/f'{name}.csv').exists():continue
 x=pd.read_csv(root/f'{name}.csv')
 v=pd.read_csv(root/f'{name}_time.csv')
 if len(v)!=60:continue
 r=x.query('valid==1 and j==15').mN
 r50=x.query('valid==1 and j==50').mN
 rows.append([name,len(r),v.loc[v.valid15==1,'ms15'].median(),r.median(),r.quantile(.9),r.max(),(r>100).sum(),len(r50),r50.median(),r50.quantile(.9),v.ms50.median(),(x[x.j>1].beta>0).mean()])
df=pd.DataFrame(rows,columns='method n15 ms15 R15 P90 max above100 n50 R50 P90_50 ms50 beta_positive'.split())
df.to_csv(root/'results.csv',index=False)
print(df.round(3).to_string(index=False))
