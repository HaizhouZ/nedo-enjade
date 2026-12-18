from pathlib import Path
import numpy as np,pandas as pd
root=Path(__file__).resolve().parent
out=[]
for tag in ['500000','10','20','50','100']:
 p=root/('times_'+tag+'.csv');c=root/('core_'+tag+'.csv')
 if not p.exists() or not c.exists():continue
 x=pd.read_csv(p);core=pd.read_csv(c)
 if len(x)!=120 or len(core)!=900:continue
 y=x.groupby('frame').mean()
 assert np.isfinite(x.R15).all()
 m=core.groupby('frame').core_ms.mean()
 out.append([tag,*[y[v].median() for v in ['ms5','ms10','ms15']],y.ms15.median()/15,y.ms15.quantile(.9),core.core_ms.median(),m.median(),y.R15.median(),y.R15.quantile(.9),*x.groupby('pass').ms15.median().tolist()])
a=pd.DataFrame(out,columns='tag ms5 ms10 ms15 per_outer p90ms15 core_median core_avg_by_frame median_R15 p90_R15 pass1 pass2'.split())
print(a.round(4).to_string(index=False))
a.to_csv(root/'timings.csv',index=False)
