import numpy as np,json,csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
meta=json.load(open('manifest.json'))
frames=[r['frame'] for r in meta['frames']]
keys=list(meta['sha256'])
names=['Official 12/05','Official 12/08','Cubic replica 500k','Cubic dual 500k','FB frozen 500k','FB recovery 500k','FB frozen 400k','FB long tail 400k']
groups=[[0,1,2,3],[4,5],[6,7]]
fig,axs=plt.subplots(3,3,figsize=(13,10),layout='constrained',sharex=True,sharey=True)
total=0
with open('summary.csv','w') as f,open('curves.csv','w') as g:
 w=csv.writer(f);w.writerow(['model','frame','r0','r30','r100','r101_150','r151_200','late_min','late_max'])
 z=csv.writer(g);z.writerow(['model','frame','repeat',*range(201)])
 for i,key in enumerate(keys):
  data=[json.load(open(f'{r}-{key}.json')) for r in range(5)]
  a=np.array([r['curves'] for r in data],float)
  assert a.shape==(5,3,201) and np.isfinite(a).all()
  for r in data:
   for n,err,_ in r['trial_checks']:
    assert n==201 and err==0
    total+=n
  mid=np.median(a[:,:,101:151],2);late=np.median(a[:,:,151:],2)
  print(key,'mid',np.median(mid,0),'late',np.median(late,0),'min',late.min(0),'max',late.max(0))
  row=next(j for j,v in enumerate(groups) if i in v)
  for j,k in enumerate(frames):
   w.writerow([key,k,*np.median(a[:,j][:,[0,30,100]],0),np.median(mid[:,j]),np.median(late[:,j]),late[:,j].min(),late[:,j].max()])
   for l,c in enumerate(a[:,j]):z.writerow([key,k,l+1,*c])
   ax=axs[row,j];col=['#455889','#b34418','#008375','#8c42a1'][groups[row].index(i)]
   ax.semilogy(np.median(a[:,j],0),lw=1.25,label=names[i],color=col)
   ax.fill_between(range(201),a[:,j].min(0),a[:,j].max(0),color=col,alpha=.08)
for i,row in enumerate(axs):
 for j,ax in enumerate(row):
  ax.grid(alpha=.18);ax.axvspan(151,200,color='grey',alpha=.07)
  if not i:ax.set_title('VTO '+Path(meta['frames'][j]['path']).stem.split('-')[1]+' / frame '+str(frames[j]))
  if not j:ax.legend(fontsize=8,loc='lower left')
fig.supxlabel('Outer iteration    /    median and range of 5 replays')
fig.supylabel('Free-vertex trial RHS RMS')
fig.suptitle('VTO  •  enjade FB  •  300 Hz     |     Top row uses transferred cubic checkpoints')
fig.savefig('vto.png',dpi=155)
print('verified',total)
