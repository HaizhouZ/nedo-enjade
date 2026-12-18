import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
a=np.genfromtxt('cumulative_250000.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
assert len(a)==120*30*4
fig,axes=plt.subplots(1,2,figsize=(10,4.2),layout='constrained')
for name,label,color in [('NeDO','NeDO 250k','#006c7b'),('BJhalf','Block Jacobi (0.5)','#d47127'),('BJthird','Block Jacobi (1/3)','#767897')]:
 x=a[a['method']==name].reshape(-1,30)
 r=x['rot'];s=x['exact'];rot=100*(r*s).sum(0)/(s*s).sum(0)
 err=np.median(x['residual'],0)
 for ax,y in zip(axes,[rot,err]):ax.plot(np.arange(1,31),y,label=label,color=color,lw=2)
axes[0].set_ylabel('Axial response / direct solve (%)')
axes[1].set_ylabel('Median relative linear response residual')
axes[1].set_yscale('log')
axes[1].axhline(1,ls=':',color='#888888')
axes[0].legend(frameon=False)
for ax in axes:
 ax.set_xticks([1,5,10,15,20,25,30]);ax.set_xlabel('Corrections within one frame');ax.grid(alpha=.2)
fig.suptitle('Rotating sphere   /   120 frozen frame-start systems   /   300 Hz')
fig.savefig('cumulative_250000.png',dpi=170)
