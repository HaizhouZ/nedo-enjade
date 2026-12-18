from pathlib import Path
import json,numpy as np,pandas as pd
models=['05','08','fb']
seeds=[318,321,322,323]
rows=[]
for m in models:
 for seed in seeds:
  for i in range(27):
   file=Path(f'fb{m}_{seed}' if m!='fb' else f'../pathfit/r{seed}')/f'{i:02}.json'
   a=json.loads(file.read_text())
   orig=json.loads((Path(f'../l{seed}')/file.name).read_text())
   assert all(a[k]==orig[k] for k in ['frame','src','path','physics'])
   for r in a['rows']:
    if r['alg']!='nedo':continue
    assert r['ok']
    g=np.array(r['gram'])
    def projection(idx):
     q=g/np.maximum(np.sqrt(np.outer(g.diagonal(),g.diagonal())),1e-80)
     u=q[idx,0]
     return u@np.linalg.pinv(q[idx][:,idx],rcond=1e-9)@u
    rows.append(dict(model=m,scene=a['src'],key=seed*100+i,step=r['step'],pre=r['pre'],post=r['post'],block=r['block']**2,blockHB=projection([2,3]),graph=projection([2,3,4,5]),local=r['blocal'],positive=1-r['wrong']))
df=pd.DataFrame(rows)
assert df.shape[0]==108*3*50
assert df[df.step==1].groupby('key').pre.apply(lambda v:v.max()/v.min()).max()<1.0001
df.to_csv('fb50.csv',index=False)
for j in [15,50]:
 print(df[df.step<=j].groupby('model')[['block','blockHB','graph','local','positive']].mean().round(4))
 print(df[df.step==j].groupby('model').post.quantile([.1,.5,.9]).unstack())
z=[]
for grid in ['tri','grid']:
 with np.load(grid+'.npz') as a:
  for k in a.files:
   if k=='kinds':continue
   cond,model=k.split('_')
   for it in [1,5,15,30,50]:
    for name,v in zip(a['kinds'],a[k][it]):
     z.append(dict(grid=grid,model=model,kappa=int(cond),init=name,step=it,energy=np.median(v[:,0]),p10=np.quantile(v[:,0],.1),p90=np.quantile(v[:,0],.9)))
pd.DataFrame(z).to_csv('quad.csv',index=False)
