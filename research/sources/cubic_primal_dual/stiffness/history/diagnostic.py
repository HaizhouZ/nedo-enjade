import pandas as pd,numpy as np
from pathlib import Path
for fn in ['cross','small']:
 if not Path(fn+'.csv').exists():continue
 a=pd.read_csv(fn+'.csv')
 assert len(a)==30*3*13
 r=a.set_index(['frame','step','physical'])
 z=r.query('variant=="native"').reindex(r.index)
 for k in ['rhs','applied']:
  r[k+'_ratio']=r[k]/z[k]
  r[k+'_wins']=r[k]<z[k]
  r[k]*=1000
 r.r0*=1000
 r.dx*=1e6
 g=r.groupby(['step','physical','variant'])
 table=g.median(numeric_only=True)
 for k in ['rhs','applied']:table[k+'_wins']=g[k+'_wins'].sum()
 table.to_csv(fn+'_summary.csv')
 print(fn,'repeat max',r.query('variant=="repeat"')[['rhs_ratio','applied_ratio']].sub(1).abs().max().to_list())
 print(table.loc[15][['dx_rel','dx_cos','rhs','rhs_ratio','rhs_wins','applied','applied_ratio','applied_wins']].round(3).to_string())
 print(table.xs('lag',level='variant')[['current_change','rhs_ratio','rhs_wins','applied_ratio','applied_wins']].round(3).to_string())
