import pandas as pd
from pathlib import Path
out=[]
for run in ('cross','small'):
 t=pd.read_csv(run+'.csv')
 for metric in ('applied','rhs'):
  for j in [5,10,15]:
   g=t[t.step==j].pivot(index='frame',columns=['physical','variant'],values=metric)*1000
   x=g.real.lag-g.real.native
   y=g.shifted.lag-g.shifted.native
   out.append(pd.DataFrame(dict(run=run,metric=metric,step=j,real_cost=x,changed_cost=y,interaction=x-y)))
r=pd.concat(out)
r.to_csv('interaction.csv')
print(r.groupby(['run','metric','step']).median().round(4))
