import json,sys,numpy as np,csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path('eval_'+sys.argv[1])
keys=['chain','matched','frozen']
data=json.loads((out/'panel.json').read_text())
pairs={}
for r in data:
 a=np.full(201,np.nan);a[:len(r['curve'])]=r['curve']
 pairs.setdefault((r['src'],r['path'],r['frame']),{})[r['model']]=a
assert len(pairs)==27
z=np.array([[v[k] for k in keys] for v in pairs.values()])
np.testing.assert_allclose(z[:,:,0],np.repeat(z[:,0:1,0],3,1),rtol=.0001,atol=1.e-6)
sphere=np.array([json.loads((out/(k+'.json')).read_text())['curve'] for k in keys])
with open(out/'summary.csv','w') as f:
 w=csv.writer(f);w.writerow(['outer','new120','old120','old500','n_new','n_old120','n_old500','paired','med_new','med_old120','med_old500','wins_vs120','wins_vs500'])
 for i in [0,10,15,20,30,50,100,150,200,slice(151,201)]:
  a,b=(np.median(sphere[:,i],1),np.median(z[:,:,i],2)) if isinstance(i,slice) else (sphere[:,i],z[:,:,i])
  ok=np.isfinite(b).all(1);v=b[ok]
  row=[i if type(i)==int else '151-200',*a,*np.isfinite(b).sum(0),ok.sum(),*np.median(v,axis=0),*(v[:,:1]<v[:,1:]).sum(0)]
  w.writerow(row); print(','.join(str(x) for x in row))
for src in sorted(set(r[0] for r in pairs)):
 m=[r[0]==src for r in pairs];print(src,np.nanmedian(b[m],0),np.isfinite(b[m]).sum(0))
fig,axs=plt.subplots(1,2,figsize=(12,4.7),layout='constrained')
for j,(label,color) in enumerate(zip(['Unit merit 120k','FB 120k','FB 500k'],['#008369','#a44818','#51638e'])):
 for ax,vals in zip(axs,[sphere[j],np.median(z[ok,j],axis=0)]):
  ax.semilogy(vals,label=label,color=color,lw=1.9)
for ax,title in zip(axs,['Rotating sphere · frame 720',f'Held-out frames · {ok.sum()} paired completions']):
 ax.grid(alpha=.2);ax.legend(frameon=False);ax.set_xlabel('Outer iteration');ax.set_title(title)
axs[0].set_ylabel('Trial RHS RMS · free vertices')
fig.savefig(out/'curves.png',dpi=160)
