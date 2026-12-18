import pandas as pd,numpy as np
from pathlib import Path
def load(p):
 d=pd.read_csv(p)
 return d[(d.j==15)&(d.frame%20==5)]
fields=['cloth','ball','ground']
src=load('native_0_0_0.csv')
for t in ['','_p90']:
 names=[n+t for n in fields]
 target=src[names].median().values
 options=[]
 for p in sorted(Path('.').glob('fit*.csv')):
  d=load(p)
  if not (len(d)==30 and d[names].notna().all().all()):continue
  y=d[names].median().values
  err=abs(np.log(y/target)).max()
  options.append([err,p.name,y])
 print(t,target)
 for e,f,z in sorted(options)[:4]:print('%.3f'%e,f,z.round())
