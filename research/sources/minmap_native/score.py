import pandas as pd, numpy as np, sys,json
from pathlib import Path
def score(tag):
 x=pd.read_csv(f'eval/cold_{tag}.csv')
 assert sorted(x.frame.unique())==list(range(605,1201,10))
 data={'step':int(tag)}
 for metric in ['rms_N','applied_rms_N','net_N','applied_net_N']:
  v=x.pivot(index='frame',columns='outer',values=metric).reindex(columns=range(16))
  allok=v.notna().all(axis=1);v=v[allok]
  data['complete']=int(len(v))
  if not len(v): continue
  for j in [0,1,5,15]:data[metric+f'_{j}']=float(v[j].median())
  data[metric+'_15_p90']=float(v[15].quantile(.9))
  for i,j in [(1,15),(5,15),(0,15)]:
   if i==0 and metric.startswith('applied_net'):continue
   z=(v[j]/v[i].replace(0,np.nan)).median()
   if np.isfinite(z):data[metric+f'_remaining_{i}_{j}']=float(z)
 print(tag,data['complete'],{k:round(v,5) for k,v in data.items() if k.startswith('rms_')},flush=True)
 p=Path('eval')/f'report_{tag}.json'
 tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(data,allow_nan=False,indent=2));tmp.replace(p)
if __name__=='__main__':
 for t in sys.argv[1:]:score(t)
