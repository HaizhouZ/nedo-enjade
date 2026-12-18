import numpy as np,json,csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path('eval')
ks=[60,180,540,720,930,1140]
names=['original_overwrite','original_dual','dual_overwrite','dual_dual']
labels=['Original / overwrite','Original / dual','Dual / overwrite','Dual / dual']
colors=['#314982','#314982','#bb5026','#bb5026']
styles=['-','--','-','--']
fig,axs=plt.subplots(2,3,sharey=True,sharex=True,figsize=(12,6.6),layout='constrained')
rows=[]
for k,ax in zip(ks,axs.flat):
    data=json.loads((out/f'sphere{k}.json').read_text())
    for name,label,col,style in zip(names,labels,colors,styles):
        for field in ['anchor','trial','gap']:
            y=np.array(data[name+'_'+field],float)
            rows.append(dict(frame=k,method=name,field=field,initial=y[0],r15=y[15],r30=y[30],r50=y[50],r100=y[100],r200=y[200],late=np.median(y[151:]),max=np.max(y)))
            if field=='anchor':ax.semilogy(y,color=col,ls=style,label=label,lw=1.45)
    ax.set_title(f'Frame {k}');ax.grid(alpha=.2);ax.axvline(15,color='gray',ls=':',lw=.8)
fig.legend(*axs.flat[0].get_legend_handles_labels(),loc='outside upper center',ncol=4,frameon=False)
fig.supxlabel('Outer iteration    •    training / inference    •    500k updates, 300 Hz')
fig.supylabel('Force RMS at committed geometry')
fig.savefig(out/'comparison.png',dpi=155)
with open(out/'summary.csv','w') as f:
    w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
for field in ['anchor','trial','gap']:
    for metric in ['r15','r30','late','max']:
        a=np.array([r[metric] for r in rows if r['field']==field]).reshape(6,4)
        print(field,metric,'median',np.median(a,0),'720',a[3])
        if field=='anchor':print(a,'wins',np.sum(a[:,2:]<a[:,:2],0))
for root in ['../official_repro/run','run']:
    records=[json.loads(l) for l in open(root+'/train.jsonl')]
    print(root,records[-1],500000/sum(r['seconds'] for r in records if r['step']==500000 or (root=='run' and r['step']==430000)))
