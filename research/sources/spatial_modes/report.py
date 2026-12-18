import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
d=np.load('grams.npz')
G,R,C,rot,curv,outer=(d[k] for k in ('G','R','C','rot','curv','outer'))
rng=np.random.default_rng(317)
idx=rng.integers(0,12,(3000,12))
def med(x):
 v=np.nanmedian(x.reshape(12,-1)[idx].reshape(len(idx),-1),axis=1)
 return np.r_[np.nanmedian(x),np.nanquantile(v,[.025,.975])]
fig,ax=plt.subplots(1,2,figsize=(10.6,4.5),layout='constrained')
for i,(name,col) in enumerate([('FB500','#265579'),('Unit 230k','#bb5227')]):
 for j,g in enumerate([G,R]):
  s=np.sqrt(g[:,:,i,i]/g[:,:,2,2])/np.sqrt(g[:,:,i,i].sum(1)/g[:,:,2,2].sum(1))[:,None]
  first=j
  vals=np.array([med(x) for x in s.T[first:]])
  print(name,j,vals.round(3))
  x=np.arange(5)[first:]+.08*(i-.5)
  ax[j].errorbar(x,vals[:,0],yerr=[vals[:,0]-vals[:,1],vals[:,2]-vals[:,0]],label=name,c=col,marker='o',capsize=3)
  if j:continue
  print('normalized rotation',med(np.abs(rot[:,i]/rot[:,2])/np.sqrt(C[:,:,i,i].sum(1)/C[:,:,2,2].sum(1))))
  for match in [1.1,1.25,1.5,2,1e6]:
   mask=abs(np.log(curv[:,2]/curv[:,5]))<np.log(match)
   print('low/high',match,sum(mask),np.median(s[mask,1]/s[mask,4]),(s[mask,1]<s[mask,4]).mean())
  for k in [1,5,15]:
   m=outer==k
   print(k,'rotation',np.median(abs(rot[m,i]/rot[m,2])),'band1 cosine',np.median(g[m,1,i,2]/np.sqrt(g[m,1,i,i]*g[m,1,2,2])))
for j,a in enumerate(ax):
 a.axhline(1,c='.4',ls='--',lw=1)
 a.set_xticks(np.arange(5)[j:],['DC','1–8','9–64','65–512','513+'][j:]);a.set_xlabel('Graph modes, low to high');a.set_ylim(0,2.1);a.grid(axis='y',alpha=.2);a.legend(frameon=False,loc='upper left')
 a.set_title(['All displacement','Rigid motion removed per layer'][j])
ax[0].set_ylabel('Relative band amplitude · PCG = 1')
fig.suptitle('Rotating sphere · 360 paired corrections · 95% frame-block bootstrap intervals')
fig.savefig('spatial.png',dpi=170)
