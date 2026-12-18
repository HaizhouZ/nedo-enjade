import json,csv,hashlib
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
m=json.load(open('manifest.json'));frames=m['frames']
tags=['05','08','R']
names=['Official Dec 05','Official Dec 08','Replica 500k']
colors=['#697c90','#007567','#ce562a']
def read(p):return json.loads(Path(p).read_text())
def load(i,k,tag,b):
 if b:return read(f'smcg/{i}-{k}.json')[tag]
 p='' if i==0 else f'r{i+1}_'
 return read(f'{p}frame{k}.json')['/'.join([tag]*3)]['curve']
x=np.array([[[[load(i,k,t,b) for k in frames] for i in range(5)] for t in tags] for b in range(2)])
assert x.shape==(2,3,5,6,201) and np.isfinite(x).all()
assert np.allclose(x[...,0],x[0,0,0,:,0],rtol=1e-4,atol=1e-7)
methods=['native','smcg']
with open('benchmark.csv','w') as f,open('curves.csv','w') as g:
 w=csv.writer(f);w.writerow(['method','weights','frame','r30','r100','r101_150','r151_200','late_min','late_max'])
 z=csv.writer(g);z.writerow(['method','weights','frame','repeat',*range(201)])
 for b,method in enumerate(methods):
  for t,tag in enumerate(tags):
   for j,k in enumerate(frames):
    a=x[b,t,:,j];l=np.median(a[:,151:],1)
    w.writerow([method,tag,k,*np.median(a[:,[30,100]],0),np.median(np.median(a[:,101:151],1)),np.median(l),l.min(),l.max()])
    for i,r in enumerate(a):z.writerow([method,tag,k,i+1,*r])
 for title,s in [('30',30),('100',100),('late',slice(151,201))]:
  a=x[...,s];a=np.median(a,-1) if a.ndim==5 else a
  med=np.median(a,2)
  print(title,med,'medians',np.median(med,-1),'wins08',np.sum(med[:,1]<med[:,2],-1),'repeat wins',np.sum(a[:,1]<a[:,2],1))
fig,axs=plt.subplots(2,3,figsize=(13,7.2),layout='constrained',sharex=True,sharey=True)
for j,ax in enumerate(axs.flat):
 for b in range(2):
  for t in range(3):
   a=np.median(x[b,t,:,j,:],0)
   ax.semilogy(a,color=colors[t],ls=['-','--'][b],lw=1.55,label=names[t]+['',' + SMCG'][b])
 ax.axvspan(151,200,color='#47556b',alpha=.065);ax.grid(alpha=.17);ax.set_title(f'Frame {frames[j]}',loc='left')
fig.legend(*axs.flat[0].get_legend_handles_labels(),loc='outside upper center',ncol=3,frameon=False)
fig.supxlabel('Outer iteration    /    Median of 5 replays    /    Shading marks iterations 151–200')
fig.supylabel('Free-vertex force RMS')
fig.savefig('benchmark.png',dpi=165)
