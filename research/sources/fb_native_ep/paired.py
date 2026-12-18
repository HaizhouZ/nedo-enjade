import numpy as np,json
from pathlib import Path
for mode in ['common','warm']:
 path=Path('complement')/(mode+'.npz')
 if not path.exists():continue
 s=np.load(path)
 for m in ['native','raw','projected']:
  x=[s[f'{k}_{m}_15'] for k in range(605,1201,10)]
  a=np.array([[np.sum(u[:,8]),u[:,0]@u[:,5]/u[:,0].sum(),u[:,0].sum()] for u in x])
  if m=='native':ref=a
  print(mode,m,'less gap, slip, load',np.sum(a<ref,0),'med ratio',np.median(a/ref,0))
rows=json.load(open('eval/panel.json'))
for j in [15,50,200]:
 a=np.array([[r['curve'][j] for r in rows if r['model']==m] for m in ('native','raw','projected')])
 print('panel',j,np.median(a/a[0],1))
