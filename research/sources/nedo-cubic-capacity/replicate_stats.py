"""Analyze all five runs without treating repeated replays as training seeds."""
from progress import jobs
import numpy as np
import json, csv
from pathlib import Path
out=Path('eval')
def read(j):
 paths=[out/f'{j}_500000{s}.json' for s in ('','_r2','_r3','_r4','_r5')]
 curves=[json.loads(p.read_text()) for p in paths]
 assert all(list(c)==['60','180','540','720','930','1140'] for c in curves)
 return 1e3*np.array([list(c.values()) for c in curves],dtype=float)
def median_table(a):
 # R x states x metrics
 per=np.concatenate((a[:,:,[15,30,100]],np.median(a[:,:,151:],2,keepdims=True)),2)
 centers=np.median(per,0)
 return per,centers
if __name__=='__main__':
 baseline=read('w96d1')
 _,base=median_table(baseline)
 rows=[]
 for job in jobs:
  a=read(job)
  assert a.shape==(5,6,201)
  if not job.startswith('hard'):
   np.testing.assert_allclose(a[:,:,0],baseline[:,:,0],rtol=1e-4,atol=1e-4)
  per,centers=median_table(a)
  for i,label in enumerate(('15','30','100','151-200')):
   med=np.median(per[:,:,i],axis=1)
   rows.append([job,label,np.median(centers[:,i]),med.min(),med.max(),int(np.sum(centers[:,i]<base[:,i])),*centers[:,i]])
  print(job,'finite',np.isfinite(a).all(),np.median(centers,0),'wins',(centers<base).sum(0))
 with open('replicates.csv','w') as f:
  w=csv.writer(f);w.writerow('model iter median_mN min_run_mN max_run_mN wins_vs_96 f60 f180 f540 f720 f930 f1140'.split());w.writerows(rows)
