import pandas as pd, numpy as np
from pathlib import Path
d=Path(__file__).resolve().parent
x=pd.read_csv(d/'embed.csv')
ix=x[(x['outer']==15)&(x.applied_rms_N>.1)].frame
rows=[]
for f in sorted(d.glob('tail_*.csv')):
 a=pd.read_csv(f)
 if len(a)!=960:continue
 assert np.isfinite(a.values).all()
 v=a.loc[a.j==15].set_index('frame')
 q=v.loc[ix]
 print(f.stem, 'median p90 max #>100',v.R.median().round(1),v.R.quantile(.9).round(1),v.R.max().round(2),sum(v.R>100))
 print(q[['R','top1','top10','bulk','cloth_n','cloth_t','ball_n','ball_t','floor_n','floor_t','maxFn','scale_um']].round(3).to_string() if 'embed_cubic' in f.stem else q.R.round(1).to_dict())
 print(a[a.frame.isin(ix)].groupby('j')[['R','scale_um','Cn','Ct','Sn','St','Gn','Gt']].median().loc[[3,5,10,15]].round(1).to_string())
 rows.append(dict(method=f.stem,median=v.R.median(),p90=v.R.quantile(.9),max=v.R.max(),over100=sum(v.R>100),top10=q.top10.median()))
pd.DataFrame(rows).to_csv(d/'tail_summary.csv',index=False)
