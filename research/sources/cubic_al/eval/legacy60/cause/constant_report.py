import pandas as pd, numpy as np
from pathlib import Path
d=Path(__file__).resolve().parent
t=[]
for f in sorted(d.glob('constant_*.csv')):
 if f.stem=='constant_summary':continue
 x=pd.read_csv(f);v=x[x.j==15].set_index('frame')
 if len(v)!=60:continue
 t.append([f.stem[9:],v.R.median(),v.R.quantile(.9),v.R.max(),(v.R>100).sum(),v.rhs.median(),v.rhs.quantile(.9),v.loc[[745,805,825,845,855,1075,1095,1195]].R.round(1).tolist()])
r=pd.DataFrame(t,columns='which R15 P90 max n100 rhs rhs90 eight'.split())
print(r.round(3).to_string(index=False))
r.to_csv(d/'constant_summary.csv',index=False)
