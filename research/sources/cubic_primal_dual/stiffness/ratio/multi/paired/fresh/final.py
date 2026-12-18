from models import *
import pandas as pd, numpy as np,json
rows=[];steps=[]
for model in paths:
 for s in [318,321,322,323]:
  for i in range(27):
   a=json.load(open(f'fb/p{model}_{s}/{i:02}.json'))
   b=json.load(open(f'fb/r{model}_{s}/{i:02}.json'))
   assert all(a[k]==b[k] for k in ('src','physics','path','frame'))
   v=pd.DataFrame(a['rows'])
   for name,t in v.groupby('alg'):
    ok=len(t)==15 and t.ok.all()
    rows.append(dict(model=model,seed=s,id=i,scene=a['src'],rule=name.split('/')[-1],ok=ok,relpath=np.linalg.norm(t.xgap)/np.linalg.norm(t.xnet) if ok else np.inf,force=t.post.iloc[-1] if ok else np.inf))
   steps.append(v.assign(model=model,key=100*s+i,scene=a['src']))
pd.concat(steps,ignore_index=True).to_csv('fb_rows.csv',index=False)
d=pd.DataFrame(rows)
d.to_csv('fb_paths.csv',index=False)
print(d.groupby(['model','rule']).relpath.median().unstack().round(3))
print(d[~d.ok].groupby(['model','rule']).size())
res=[]
for l in ['cubic','hard']:
 f=pd.concat([pd.read_csv(l+k+'_paths.csv',dtype={'weight':str})for k in ('','mix')])
 for (w,r),v in f.groupby(['weight','rule']):
  a=v[v.step==15]
  z=v.groupby('frame').apply(lambda t:np.linalg.norm(t['diff'])/np.linalg.norm(t.net),include_groups=False)
  res.append(dict(law=l,model=w,rule=r,median_relpath=z.median(),p90_relpath=z.quantile(.9),network_mN=a.rnet.median(),rule_mN=a.rfit.median(),net_wins=(a.rnet<a.rfit).sum()))
pd.DataFrame(res).to_csv('spin_summary.csv',index=False)
