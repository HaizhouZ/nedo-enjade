import numpy as np
import matplotlib.pyplot as plt
def load(p):
 return np.genfromtxt(p+'.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
a=load('live');b=load('scaled')
fig,ax=plt.subplots(1,2,figsize=(11,4.75),sharey=True)
for d,name,color in [(a[a['kind']=='quad'],'Frozen quadratic (PCG)','#126284'),(a[a['kind']=='merit'],'FB merit (H-preconditioned L-BFGS)','#ba4c22'),(b[b['kind']=='merit'],'FB merit (scalar L-BFGS)','#7253a7')]:
 assert len(d)==360
 y=np.column_stack([d['pre'][::30],d['rhs'].reshape(12,30)])
 time=d['ms'].copy().reshape(12,30)
 t=np.column_stack([np.zeros(12),np.cumsum(time,axis=1)])
 for i,x in enumerate([np.arange(31),np.median(t,axis=0)]):
  q=np.percentile(y,[25,50,75],axis=0)
  ax[i].plot(x,q[1],lw=2,label=name,color=color)
  ax[i].fill_between(x,q[0],q[2],color=color,alpha=.11,edgecolor='none')
for a in ax:
 a.set_yscale('log');a.grid(axis='y',alpha=.22);a.spines[['top','right']].set_visible(False)
ax[0].set_ylabel('Native trial force RMS');ax[0].set_xlabel('Outer iteration')
ax[1].set_xlabel('Median cumulative diagnostic time (ms)');ax[1].set_xscale('symlog',linthresh=20)
ax[1].set_xlim(0,6500);ax[1].set_xticks([0,10,20,50,100,200,500,1000,2000,5000],labels=["0","10","20","50","100","200","500","1k","2k","5k"]);ax[0].set_xlim(0,30)
fig.suptitle('Rotating sphere   /   12 matched frames   /   median and interquartile range',fontsize=12)
fig.legend(*ax[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.935),ncol=3,frameon=False,fontsize=9)
fig.text(.5,.022,'Timings include state restoration and scoring, plus graph compilation on the first frame.',ha='center',fontsize=8,color='#565656')
fig.tight_layout(rect=(0,.05,1,.925));fig.savefig('trial_all.png',dpi=180)
