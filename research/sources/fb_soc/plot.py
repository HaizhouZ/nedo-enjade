import csv, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':10})
fig,axes=plt.subplots(2,2,figsize=(11,6.5),layout='constrained')
a,b,c,d=axes.flat
rows=list(csv.DictReader(open('fixed60/full.csv')))
for tag,title,color in [('parent','Secant 210k','#596a92'),('soc','SOC +6k','#bb4629')]:
 r=[x for x in rows if x['model']==tag]
 for ax,key in [(a,'merit_J'),(b,'soc_J')]:
  v=np.array([float(x[key]) for x in r]).reshape(60,15)*1000
  ax.semilogy(np.arange(1,16),np.median(v,axis=0),label=title,color=color,lw=2)
  ax.set_xticks([1,5,10,15]);ax.set_xlabel('Outer iteration')
a.set_title('Full merit · median across 60 frames (mJ)')
b.set_title('All-contact SOC term · median (mJ)')
for tag,title,color in [('../fb_multisecant/eval/210k/fbmultisecant_settled','Secant 210k','#596a92'),('eval/fbsoc_settled','SOC +6k','#bb4629'),('rollout/PCG5x8_settled','PCG 5×8','#008774')]:
 data=np.load(tag+'.npz')
 end=min(1200,len(data['stats'])-int(str(data['error'])!='null'))
 m=data['metrics'][600:end,-1,0].astype(float)
 if not len(m):continue
 idx=np.arange(601,end+1)
 c.semilogy(idx,m[:,1],label=title,color=color,lw=1.3)
 denom=np.cumsum(.6*m[:,5])
 d.plot(idx,100*(1+np.cumsum(m[:,9])/np.maximum(denom,1e-20)),label=title,color=color,lw=1.6)
for ax in (c,d):
 ax.axvline(846,color='#bb4629',linestyle=':',lw=1)
 ax.text(854,.87,'SOC stopped at 846',transform=ax.get_xaxis_transform(),color='#9c381e',fontsize=8)
c.set_title('Continuous spin · normal load (N)')
d.set_title('Continuous spin · cumulative dissipation gap (%)')
for ax in [c,d]:ax.set_xlabel('Frame')
for ax in axes.flat:ax.grid(alpha=.17)
a.legend(frameon=False);c.legend(frameon=False)
fig.savefig('eval/compare.png',dpi=160)
