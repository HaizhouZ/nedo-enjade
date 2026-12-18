import numpy as np
from pathlib import Path
root=Path(__file__).resolve().parent
for name in ['cubic','fb']:
 a=np.genfromtxt(root/(name+'.csv'),delimiter=',',names=True)
 assert len(a)==360
 print(name,'move',np.percentile(a['move'],[50,95,100]))
 if name=='fb':
  for key in ('err','ballerr','newdual'):print(key,np.percentile(a[key],[50,95,100]))
 for j in (0,1,5,15):
  b=a if not j else a[a['outer']==j]
  for tag in ('all','ball','contact'):
   def med(k):return np.nanmedian(b[tag+k])
   print(j,tag,'cos,rel,gain,+,v+,sy/sh',np.round([med('cos'),med('rel'),med('gain'),sum(b[tag+'sy']>0),med('vpos'),np.median(b[tag+'sy']/b[tag+'sh'])],4),end=' ')
   if name=='fb':print('fixed,same,delta,unmatched,same+,improved',np.round([med('fixedcos'),med('samecos'),med('matched'),med('unmatched'),sum(b[tag+'samesy']>0),sum(b[tag+'samecos']>b[tag+'cos'])],4))
   else:print()
