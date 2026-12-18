import pandas as pd, numpy as np
from pathlib import Path
out=[]
for name in ['fb','matched','soft','normal']:
 if not Path(name+'_release.csv').exists():continue
 x=pd.read_csv(name+'_release.csv')
 assert len(x)==30*12*3
 y=x.query('phase in [1,-1]').groupby(['frame','iteration','period'])[['rhs','applied','restored_rhs']].mean()
 for k in ['rhs','applied','restored_rhs']:
  y[k+'_vsDC']=y[k]/y[k].unstack().loc[:,0].reindex(y.index.droplevel(2)).values
 y['wins']=y.applied_vsDC<1
 out.append(y.reset_index().assign(law=name))
z=pd.concat(out)
z.to_csv('release_paired.csv',index=False)
g=z.groupby(['law','iteration','period'])
r=g.median(numeric_only=True);r['wins']=g.wins.sum()
print(r.query('iteration==17')[['applied','applied_vsDC','restored_rhs_vsDC','wins']].round(3))
r.to_csv('release_summary.csv')
