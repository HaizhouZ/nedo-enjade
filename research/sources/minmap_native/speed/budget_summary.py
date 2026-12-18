import pandas as pd,numpy as np
from pathlib import Path
root=Path(__file__).resolve().parent
x=pd.read_csv(root/'times_500000.csv').groupby('frame').mean()
out=[]
def add(name,t,r):
 out.append([name,t.median(),t.quantile(.9),r.median(),r.quantile(.9),r.max(),sum(t<x.ms15),sum(r<x.R15),sum((t<x.ms15)&(r<x.R15))])
add('NeDO15',x.ms15,x.R15)
for s in [10,20]:
 b=pd.read_csv(root/f'budget_{s}.csv')
 assert len(b)==360
 for j,y in b.groupby('j'):
  v=y.set_index('frame');add(f'{j}x{s}',v.ms,v.R)
d=pd.DataFrame(out,columns='method ms p90_ms mN p90_mN worst_mN faster lower_R both'.split())
print(d.round(3).to_string(index=False))
d.to_csv(root/'budget_summary.csv',index=False)
