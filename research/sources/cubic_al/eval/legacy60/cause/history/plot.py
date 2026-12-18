import numpy as np,pandas as pd
from matplotlib import pyplot as plt
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#bac6cc','axes.unicode_minus':False})
g=pd.read_csv('../signal_FF.csv').query("j==3").set_index('frame').grad_z
def read(k):return pd.read_csv('../constant_r3_'+k+'.csv').query('j==15').set_index('frame').R
r=pd.DataFrame(dict(grad_z=g,R15=read('1'),z150=read('15z'),z135=read('135z')))
r.to_csv('sphere_effect.csv')
z=pd.read_csv('fixed_F.csv').query('j==3').groupby(['step','model']).gainZ.median().unstack()
z.to_csv('gain_history.csv')
f,axes=plt.subplots(1,2,figsize=(11.8,4.1),layout='constrained',gridspec_kw={'width_ratios':[1.1,1]})
b='#28548B';o='#b74a1c'
ax=axes[0]
ax.set_title('同一批 FB 输入上的第 3 轮竖直尺度倍率',loc='left',pad=13)
for k,c,l in [('C',o,'三次近端'),('F',b,'FB')]:
 ax.plot(z.index/10000,z[k],c=c,label=l,lw=1.8)
ax.axhline(1,c='#727780',ls='--',lw=.9)
ax.set_xlabel('训练步数（万）');ax.set_ylabel('60 帧中位数（倍）')
ax.grid(axis='y',alpha=.2);ax.legend(frameon=False,ncol=2,loc='upper right')
ax=axes[1]
ax.set_title('FB 第 3 轮只放大竖直尺度对第 15 轮的影响',loc='left',pad=13)
t=r[r.R15>100];i=np.arange(len(t))
ax.bar(i-.2,t.R15,.38,color=b,label='原尺度')
ax.bar(i+.2,t.z150,.38,color=o,label='1.5 倍')
ax.set_xticks(i,[str(k) for k in t.index]);ax.set_ylabel('力残差（mN）');ax.set_xlabel('基准残差超过 100 mN 的 8 帧')
ax.grid(axis='y',alpha=.2);ax.legend(frameon=False)
f.savefig('scale_history.png',dpi=160)
