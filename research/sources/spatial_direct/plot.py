import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
d=np.load('stats.npz');G=d['G'];rot=d['rot']
rng=np.random.default_rng(317);idx=rng.integers(0,12,(2000,12))
fig,ax=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
for i,(name,c) in enumerate(zip(['FB500','Unit 230k','PCG8','PCG8 + line search'],['#265579','#bb5227','#018067','#725aaa'])):
 gain=G[:,:,i,4]/G[:,:,4,4]
 cosine=G[:,:,i,4]/np.sqrt(G[:,:,i,i]*G[:,:,4,4])
 for a,x in zip(ax,[gain,cosine]):
  boot=np.median(x.reshape(12,30,5)[idx].reshape(len(idx),360,5),1)
  lo,hi=np.quantile(boot,[.025,.975],axis=0)
  y=np.median(x,0)
  a.plot(range(5),y,'o-',color=c,label=name,markersize=4)
  a.fill_between(range(5),lo,hi,color=c,alpha=.09)
 for col,v in [('rotation',rot[:,i]/rot[:,4]),('low minus high',gain[:,1]-gain[:,4])]:
  dist=np.median(v.reshape(12,30)[idx].reshape(len(idx),360),1)
  print(name,col,np.round([np.median(v),*np.quantile(dist,[.025,.975])],4))
for a,t in zip(ax,['Projection onto exact correction','Cosine with exact correction']):
 a.axhline(1,ls='--',color='.35',lw=1);a.set_title(t);a.grid(alpha=.18)
 a.set_xticks(range(5),['DC','1–8','9–64','65–512','513+']);a.set_xlabel('Graph modes, low to high');a.set_ylim(-.05,1.16)
ax[0].legend(fontsize=9,loc='best',framealpha=.8,ncol=2)
fig.suptitle('Same frozen primal system · 360 paired states · median with 95% block bootstrap intervals')
fig.savefig('direct.png',dpi=170)
