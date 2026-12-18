import json,csv,numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
frames=json.load(open('manifest.json'))['frames']
a=[[json.load(open(f'{p}frame{k}.json')) for k in frames] for p in ['','r2_','r3_','r4_','r5_']]
keys=list(a[0][0])
def collect(k,m):
 v=np.array([[x[k][m] for x in r] for r in a]);assert np.isfinite(v).all()
 return v
c={k:collect(k,'curve') for k in keys}
for k,v in c.items():
 assert v.shape==(5,6,201)
 np.testing.assert_allclose(v[:,:,0],c[keys[0]][:,:,0],rtol=1e-4,atol=1e-7)
 assert np.array_equal(v[:,:,:31],c['/'.join([k.split('/')[0]]*3)][:,:,:31])
L={k:np.median(v[:,:,151:],2) for k,v in c.items()}
with open('summary.csv','w') as f:
 w=csv.writer(f);w.writerow(['prefix/direction/scale','frame','r30','r51_100','r101_150','r151_200','late_min','late_max','late_scale','late_actual_update_rms'])
 for k,v in c.items():
  vals=[np.median(x,0) for x in [v[:,:,30],np.median(v[:,:,51:101],2),np.median(v[:,:,101:151],2),L[k]]]+[L[k].min(0),L[k].max(0)]+[np.median(np.median(collect(k,m)[:,:,150:],2),0) for m in ['scale','step']]
  for j,i in enumerate(frames):w.writerow([k,i,*[z[j] for z in vals]])
  print(k,'late',vals[3],'dx',vals[-1][3:],'scale',vals[-2][3:])
for tag in ['R','08']:
 for d in ['R','08']:
  i=L[f'{tag}/{d}/08']<L[f'{tag}/{d}/R']
  print('08 scale wins',tag,d,i.sum(0))
fig,axs=plt.subplots(2,3,figsize=(12,6.8),layout='constrained')
for i,ax in enumerate(axs.flat):
 for k,col,lab in [('R/R/R','#b34a23','Replica'),('08/08/08','#006658','Official Dec 08'),('R/R/08','#3366cc','Replica + Dec 08 scale'),('R/08/R','#9771ad','Replica + Dec 08 direction')]:
  x=c[k][:,i];lo,med,hi=np.percentile(x,[0,50,100],axis=0)
  start=31 if k in ['R/R/08','R/08/R'] else 0
  ax.semilogy(range(start,201),med[start:],color=col,lw=1.5,label=lab)
  ax.fill_between(range(start,201),lo[start:],hi[start:],color=col,alpha=.09)
 ax.grid(alpha=.2);ax.axvline(30,color='#676767',ls=':',lw=1);ax.set_title(f'Frame {frames[i]}',loc='left')
fig.legend(*axs.flat[0].get_legend_handles_labels(),loc='outside upper center',ncol=4,frameon=False)
fig.supxlabel('Outer iteration   /   output swaps start at iteration 31   /   median and range of 5 repeats')
fig.supylabel('Force RMS on free vertices')
fig.savefig('fixed.png',dpi=160)
