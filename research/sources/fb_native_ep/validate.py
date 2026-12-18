import json,numpy as np
data=json.load(open('eval/panel.json'))
rows=[[x for x in data if x['model']==m] for m in ('native','projected','literal')]
for r in rows:assert [(x['path'],x['frame']) for x in r]==[(x['path'],x['frame']) for x in rows[0]]
for j in [15,50,200]:
 a=np.array([[x['curve'][j] if len(x['curve'])>j else None for x in r] for r in rows],float)
 print(j,'valid',np.isfinite(a).sum(1),'median',np.nanmedian(a,1),'paired median ratio',np.nanmedian(a/a[0],1),'wins',np.sum(a<a[0],1))
