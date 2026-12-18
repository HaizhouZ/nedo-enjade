import json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path('eval_%06d'%int(sys.argv[1]))
models=json.loads((out/'models.json').read_text())
panel=json.loads((out/'panel.json').read_text())
fig,ax=plt.subplots(figsize=(8,4.5),layout='constrained')
results={}
for k,label,color in zip(models,['Full merit','Schur quadratic','Original FB'],['#cc6922','#006992','#687568']):
 c=np.array(json.loads((out/(k+'.json')).read_text())['curve'])
 ax.semilogy(c,label=label,color=color,lw=1.8)
 rows=[r for r in panel if r['model']==k]
 ids=[(r['src'],r['path'],r['frame']) for r in rows]
 if k=='merit':keys=ids
 assert keys==ids
 a=np.array([r['curve']+[None]*(201-len(r['curve'])) for r in rows],float)
 results[k]=np.median(a[:,151:],axis=1)
 print(k,'sphere',c[[0,10,30,50,100,200]],np.median(c[151:]),'panel',len(rows),np.isfinite(results[k]).sum(),np.nanmedian(results[k]),'median @30,50,100,200',np.nanmedian(a[:,[30,50,100,200]],0))
for k in ['merit','frozen']:
 x,y=results['schur'],results[k]
 print('vs',k,'wins',sum(x<y),'paired',np.isfinite(x+y).sum(),'median ratio',np.nanmedian(x/y))
 for i in range(0,len(x),3):print(keys[i][0],np.round(x[i:i+3]/y[i:i+3],3))
ax.set(xlabel='Correction within the same timestep',ylabel='Trial force residual RMS',title=f'Rotating sphere  /  frame 720  /  {int(sys.argv[1]):,} training updates',xlim=(0,200))
ax.grid(alpha=.22,which='both');ax.legend(frameon=False);fig.savefig(out/'sphere.png',dpi=180)
