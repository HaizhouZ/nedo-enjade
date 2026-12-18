import json,numpy as np
from pathlib import Path
for k in [60,180,540,720,930,1140]:
 def read(f):return np.array(json.load(open(f'{f}-{k}.json')))
 z=read('quality')
 assert z.shape==(1000,4) and (z[:,3]<0).all() and np.isfinite(z).all()
 assert z[:,2].max()<.001
 a=read('full');b=read('stable')
 v=np.median(a[-50:]);err=abs(np.median(b[-50:])/v-1)
 assert err<.1
 print(k,'200 vs 1000 PCG median difference %.3f%%'%(err*100),'max inner error %.3g'%max(z[:,2]),'contacts',min(z[:,0]),max(z[:,0]))
sw=json.load(open('switch.json'))
for date in ['05','08']:
 rows=[x for x in sw if x['date']==date]
 assert len(rows)==6
 print(date,'max gradient change from requery',max(abs(x['pcg'][0]/x['original']-1) for x in rows))
 print('PCG handoff',np.median([x['pcg'] for x in rows],axis=0)[[0,1,5,10]])
 print('drop',np.median([x['pcg'][0]/x['pcg'][10] for x in rows]))
