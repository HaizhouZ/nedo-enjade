import numpy as np,matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
d=np.genfromtxt('fbcheck.csv',delimiter=',',names=True)
d=d[d['frame']>600]
fig,axes=plt.subplots(2,1,figsize=(10.4,6.4),sharex=True,layout='constrained')
for r,c in zip([1,5,15],['#126785','#d27621','#73389d']):
 a=d[d['outer']==r]
 axes[0].semilogy(a['frame'],a['ratio'],color=c,label=f'Outer {r}',lw=1.6)
axes[0].axhline(1,ls='--',lw=1,color='k',alpha=.5,label='Inertia alone')
axes[0].set_ylabel('Curvature / inertia')
axes[0].set_title('Five-layer cloth · Rotation about the driven sphere axis · FB500 at 300 Hz',loc='left')
a=d[d['outer']==5]
for name,label,c in [('ground_t','Ground tangent','#b15025'),('sphere_t','Sphere tangent','#226a9b'),('normal','All normal contact','#7d8b94'),('bulk','Shell','#268767')]:
 axes[1].semilogy(a['frame'],a[name],lw=1.4,label=label,c=c)
axes[1].set_ylabel('Contribution / inertia · outer 5')
axes[1].set_xlabel('Frame')
for ax in axes:
 ax.set_xlim(600,1200)
 ax.grid(alpha=.18)
 ax.legend(ncol=4,fontsize=9,loc='upper center',framealpha=.9)
 ax.set_ylim(top=ax.get_ylim()[1]*2.7)
fig.savefig('rotation.png',dpi=170)
for label,group in [('all',d),('early',d[d['frame']<=700]),('middle',d[(d['frame']>800)&(d['frame']<=1000)]),('late',d[d['frame']>1000])]:
 print(label,len(group),{k:round(np.median(group[k]),6) for k in ['ratio','trace_mean','ground_t','sphere_t','normal','bulk','cos']},'fraction <2',np.mean(group['ratio']<2))
