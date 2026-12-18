import numpy as np,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def read(path):return json.load(open(path+'/720.json'))
pcg,old=read('../fb_sphere/exact');oh=read('../fb_sphere/head')[0]
new=read('exact')[0];nh=read('head')[0]
fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained',sharey=True)
for ax,name,base,test in zip(axs,['Exact SMCG','Learned step'],[old,oh],[new,nh]):
 for r,label,col in [(pcg,'PCG100','#364d83'),(base,'Previous FB','#d45b25'),(test,'300 Hz · 6k EMA','#017b79')]:
  a=np.array([r['initial'],*r['curve']],float)
  assert abs(a[0]-pcg['initial'])<1e-6
  print(name,label,r['ok'],r['n'],[float('%.4g'%a[j]) for j in (0,20,50,100,200) if j<len(a)],'last 50',np.median(a[151:]) if len(a)==201 else None)
  ax.semilogy(a,label=label,color=col,lw=1.5)
 ax.set_title(name);ax.set_xlabel('Outer iteration');ax.grid(alpha=.2);ax.legend(frameon=False)
axs[0].set_ylabel('Free-vertex RHS RMS');fig.savefig('fixed300.png',dpi=155)
