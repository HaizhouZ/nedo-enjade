from pathlib import Path
import json,numpy as np,csv
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
ks=[60,180,540,720,930,1140]
out=Path('eval')
colors=['#ba5322','#26528b','#008579']
labels=['Official Dec 05','Official Dec 08','Reproduction 500k']
fig,axs=plt.subplots(2,3,sharey=True,sharex=True,figsize=(12,6.5),layout='constrained')
rows=[]
for k,ax in zip(ks,axs.flat):
 curves=json.load(open(out/f'sphere{k}.json'))
 for (name,curve),label,col in zip(curves.items(),labels,colors):
  y=np.array(curve)
  assert len(y)==201 and np.isfinite(y).all()
  rows.append(dict(frame=k,model=name,initial=y[0],r15=y[15],r30=y[30],r50=y[50],r100=y[100],r200=y[200],late=np.median(y[151:])))
  ax.semilogy(y,color=col,lw=1.45,label=label)
 ax.set_title(f'Frame {k}    /    {k/300:.2f} s',fontsize=11)
 ax.axvline(15,ls=':',lw=.8,color='gray');ax.grid(True,alpha=.18)
fig.legend(*axs.flat[0].get_legend_handles_labels(),loc='outside upper center',ncol=3,frameon=False)
fig.supxlabel('Outer iteration    ·    dotted line = 15 iterations in the sphere preset')
fig.supylabel('Force RMS (official gradient)')
fig.savefig(out/'comparison.png',dpi=160)
with open(out/'summary.csv','w') as f:
 w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
for name in curves:
 d=[r for r in rows if r['model']==name]
 print(name,'medians',{m:round(float(np.median([r[m] for r in d])),9) for m in ['r15','r30','r100','late']})
 print('720',next(r for r in d if r['frame']==720))
for key in ('r15','late'):
 a=np.array([r[key] for r in rows]).reshape(6,3)
 print(key,'per-frame factors vs 05 / 08',a[:,2,None]/a[:,:2])
