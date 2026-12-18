import csv,json,numpy as np
from pathlib import Path
r=[json.loads(x) for x in open('train/train.jsonl')]
a,b=r[1],r[-1]
print('steps',b['step'],'s',b['seconds'],'steps/s',b['step']/b['seconds'],'after first100',(b['step']-a['step'])/max(b['seconds']-a['seconds'],.001),'peak sampled device GiB',max(y['memory_gib'] for y in r))
print('finite metrics',all(np.isfinite([x['merit_J'],x['raw_sample_grad_max'],x['grad_norm']]).all() for x in r),'backprop fraction',np.mean([x['backprop_fraction'] for x in r[1:]]))
hot=[100/(v['seconds']-u['seconds']) for u,v in zip(r[1:],r[2:]) if u['step']%600 and v['step']%600]
print('median hot',np.median(hot))
if not Path('fixed60/full.csv').exists():quit()
rows=list(csv.DictReader(open('fixed60/full.csv')))
for j in (1,5,15):
 z=[]
 for label in ['parent','soc']:
  q=[x for x in rows if x['model']==label and int(x['round'])==j]
  if len(q)!=60:break
  data=np.array([[float(x[k]) for k in ('merit_J','dyn_J','soc_J')] for x in q])
  assert np.isfinite(data).all() and np.allclose(data[:,0],data[:,1:].sum(1),rtol=2e-6)
  z.append(data)
  print(j,label,'median and p90 microJ',np.percentile(data,[50,90],axis=0)*1.e6)
 if len(z)==2:print('paired lower counts',np.sum(z[1]<z[0],axis=0))
