import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import LogFormatterMathtext
a=np.genfromtxt('live.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
fig,ax=plt.subplots(1,2,figsize=(10,4.3),sharey=True)
for kind,name,color in [('quad','Frozen quadratic','#126284'),('merit','Post-eval FB merit','#ba4c22')]:
 d=a[a['kind']==kind]
 assert len(d)==360
 y=np.column_stack([d['pre'][::30],d['rhs'].reshape(12,30)])
 time=d['ms'].copy().reshape(12,30)
 t=np.column_stack([np.zeros(12),np.cumsum(time,axis=1)])
 for i,x in enumerate([np.arange(31),np.median(t,axis=0)]):
  q=np.percentile(y,[25,50,75],axis=0)
  ax[i].plot(x,q[1],lw=2,label=name,color=color)
  ax[i].fill_between(x,q[0],q[2],color=color,alpha=.14,edgecolor='none')
for a in ax:
 a.set_yscale('log');a.grid(axis='y',alpha=.22);a.spines[['top','right']].set_visible(False)
ax[0].set_ylabel('Native trial force RMS');ax[0].set_xlabel('Outer iteration');ax[0].legend(frameon=False,fontsize=9)
ax[1].set_xlabel('Median cumulative diagnostic time (ms)');ax[1].set_xscale('symlog',linthresh=20)
fig.suptitle('Rotating sphere   /   12 matched frames   /   median and interquartile range',fontsize=12)
fig.text(.5,.022,'Timings include state restoration and scoring. Includes initial graph compilation in the first frame.',ha='center',fontsize=8,color='#565656')
fig.tight_layout(rect=(0,.05,1,1));fig.savefig('trial.png',dpi=180)
