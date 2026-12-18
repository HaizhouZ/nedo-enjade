import numpy as np, json,csv
from pathlib import Path
from collections import defaultdict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
frames=[60,180,540,720,930,1140]
tags=['05','08','R'];vkeys=['official05','official08','cubic','cubic_dual','fb500','chain500','fb400','tail400']
vs=[118,47,190]
ts=np.array([*range(0,101,10),*range(101,201)])
def read(p):return json.loads(p.read_text())
groups={}
for path in sorted(Path('cubic').glob('*.json')):
 rep,k,m=path.stem.split('-')
 for tag,series in read(path).items():
  assert list(map(int,series.keys()))==list(ts)
  groups.setdefault((m,tag,int(k)),{})[int(rep)]=np.array(list(series.values()))
for path in sorted(Path('vto').glob('*.json')):
 rep,tag=path.stem.split('-')
 rows=read(path);assert list(map(int,rows))==list(ts)
 for j,k in enumerate(vs):
  groups.setdefault(('FB',tag,k),{})[int(rep)]=np.array(list(rows.values()))[:,j]
def summary():
 with open('results.csv','w') as f,open('samples.csv','w') as h:
  wr=csv.writer(f);ws=csv.writer(h)
  wr.writerow(['method','weights','frame','repeats','rms30','J30','rms100','J100','rms101_150','J101_150','rms151_200','J151_200','J_late_min','J_late_max','max_rel_error','max_rhs_diff'])
  ws.writerow(['method','weights','frame','repeat','iteration','rms','joules','pcg_rel_error','rhs_rel_difference'])
  for key,d in sorted(groups.items()):
   x=np.stack(list(d.values()))
   for r,v in d.items():
    for t,row in zip(ts,v):ws.writerow([*key,r,t,*row])
   assert np.isfinite(x).all() and (x[:,:,1]>=0).all()
   def stats(mask):return np.median(np.median(x[:,mask,:2],1),0)
   late=np.median(x[:,-50:,1],1)
   wr.writerow([*key,len(d),*stats(ts==30),*stats(ts==100),*stats((ts>100)&(ts<=150)),*stats(ts>150),late.min(),late.max(),x[:,:,2].max(),x[:,:,3].max() if x.shape[2]>3 else ''])
 for meth in ['native','smcg','FB']:
  q=[np.stack(list(g.values())) for k,g in groups.items() if k[0]==meth]
  if not q:continue
  a=np.concatenate(q);print(meth,len(a),np.percentile(a[:,:,2:],[50,99,100],axis=(0,1)), 'rel>1e-3',np.sum(a[:,:,2]>1e-3))
def plot(name,panel,lines):
 fig,axes=plt.subplots(2,len(panel),figsize=(4.5*len(panel),6.7),sharex=True,layout='constrained')
 for i,k in enumerate(panel):
  for m,tag,label,color,style in lines:
   a=np.stack(list(groups[m,tag,k].values()))
   for j in range(2):
    ax=axes[j,i];lo,y,hi=np.percentile(a[:,:,j],[0,50,100],0)
    ax.semilogy(ts,y,label=label,color=color,ls=style,lw=1.4)
    ax.fill_between(ts,lo,hi,color=color,alpha=.08)
  axes[0,i].set_title(f'Frame {k}')
  for ax in axes[:,i]:ax.grid(alpha=.2);ax.axvspan(151,200,color='gray',alpha=.06)
 axes[0,0].set_ylabel('Force RMS (N)');axes[1,0].set_ylabel('Predicted reduction (J)')
 fig.supxlabel('Outer iteration    /    Median and range of 5 replays')
 fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside upper center',ncol=min(4,len(lines)),frameon=False)
 fig.savefig(name+'.png',dpi=150);plt.close(fig)
summary()
if all(len(groups.get((m,k,f),{}))==5 for f in frames for k in tags for m in ('native','smcg')):
 for i in (0,3):
  plot('sphere'+str(i),frames[i:i+3],[(m,k,lab+(' + SMCG' if m=='smcg' else ''),col,'--' if m=='smcg' else '-') for m in ['native','smcg'] for k,lab,col in zip(tags,['Dec 05','Dec 08','Replica'],['#566984','#007869','#c94e25'])])
if all(len(groups.get(('FB',k,f),{}))==5 for f in vs for k in vkeys):
 for name,keys in [('vto',vkeys[4:]),('transfer',vkeys[:4])]:
  plot(name,vs,[('FB',k,k,col,'-') for k,col in zip(keys,['#2659a3','#bf4612','#007d62','#8e539f'])])
