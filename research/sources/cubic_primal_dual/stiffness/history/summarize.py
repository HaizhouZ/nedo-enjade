import pandas as pd, numpy as np,sys
for fname in sys.argv[1:]:
 r=pd.read_csv(fname+'.csv').set_index(['frame','step'])
 orig=r.query("variant=='original'")
 assert len(orig)==90 and r.notna().all().all()
 orig=orig.reindex(r.index)
 for k in ['rhs','applied']:
  r[k+'_ratio']=r[k]/orig[k];r[k+'_better']=r[k]<orig[k]
  r[k+'_delta']=1000*(r[k]-orig[k])
 for k in ['current','prev','rhs','applied','history_change','applied_before','delta_gradient']:r[k]*=1000
 r['history_part']=r.history_change/r.delta_gradient
 r['dx']*=1e6
 z=r.groupby(['step','variant'],sort=False).median(numeric_only=True)
 for key in ['rhs','applied']:
  z[key+'_wins']=r.groupby(['step','variant'])[key+'_better'].sum()
 z.to_csv(fname+'_summary.csv')
 print(z.loc[15][['history_part','dx_rel','dx_cos','scale','rhs','rhs_ratio','rhs_wins','applied','applied_ratio','applied_wins']].round(3).to_string())
 print(z.loc[(slice(None),['original','lambda','zero_g','reverse']),['current','rhs','rhs_ratio','rhs_wins','applied_before','applied','applied_ratio','applied_wins']].round(3).to_string())
 print('noise',r.query('variant=="repeat"')[['rhs_ratio','applied_ratio']].quantile([0,.5,1]))
