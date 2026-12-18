from monitor import new,old,records
from pathlib import Path
import json,numpy as np,pandas as pd
curves=[]
for path in sorted(new.glob("val_*.json")):
 for name,folder in [('new',new),('old',old)]:
  v=json.loads((folder/path.name).read_text())
  for label,k in [('cold','records'),('warm','warm_records')]:
   for r in v[k]:
    if r.get('outer')!=15:continue
    curves.append(dict(name=name,step=v['step'],phase=label,family=r['family'],clip=r['clip'],frame=r['frame'],valid=r['valid'],committed=r.get('committed',False),rms_mN=r.get('force_rms_N',np.nan)*1000,net_N=r.get('net_force_N',np.nan),soc_J=r.get('soc_J',np.nan)))
d=pd.DataFrame(curves)
if not len(d):quit()
d.to_csv('validation.csv',index=False)
rows=[]
for (step,phase),x in d.groupby(['step','phase']):
 u=x[(x.name=='new')&x.valid].set_index(['family','clip','frame'])
 v=x[(x.name=='old')&x.valid].set_index(['family','clip','frame'])
 shared=u.index.intersection(v.index)
 assert len(shared)==len(set(u.index.get_level_values(0)).intersection(v.index.get_level_values(0)))
 a=u.loc[shared,'rms_mN'];b=v.loc[shared,'rms_mN']
 rows.append(dict(step=step,phase=phase,valid=len(u),baseline_valid=len(v),committed=u.committed.sum(),old_committed=v.committed.sum(),shared=len(shared),new_mN=a.median(),old_mN=b.median(),wins=(a<b).sum(),median_ratio=(a/b).median(),new_max_mN=a.max(),old_max_mN=b.max()))
s=pd.DataFrame(rows);s.to_csv('paired.csv',index=False)
print(s.tail(6).round(4).to_string(index=False))
