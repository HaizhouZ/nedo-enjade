from pathlib import Path
import numpy as np,matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
root=Path(__file__).parent
a=np.load(root/'ratio.npy')*100
a=np.where(np.isfinite(a).all(0)[None],a,np.nan)
mpl.rcParams['font.family']='Noto Sans CJK JP'
fig,ax=plt.subplots(figsize=(9,4.7))
fig.subplots_adjust(left=.095,right=.875,bottom=.21,top=.83)
x=np.arange(1,16)
for b,c,label in zip(a,['#2554bd','#007d6b'],['FB500','PCG ×8']):
 l,m,h=np.nanpercentile(b,[25,50,75],axis=1)
 ax.fill_between(x,l,h,color=c,alpha=.115,lw=0)
 ax.plot(x,m,'o-',lw=2.2,color=c,label=label,ms=4)
 ax.text(15.22,m[-1],f'{m[-1]:.2f}%',va='center',color=c,fontweight='bold')
ax.yaxis.set_major_formatter(PercentFormatter(100))
ax.set(xlim=(.9,15.15),ylim=(-1,103),xticks=x,xlabel='帧内迭代轮次')
ax.grid(axis='y',color='#dfe5ed');ax.spines[['top','right','left']].set_visible(False)
ax.legend(frameon=False,loc='upper right')
fig.text(.04,.912,'旋转球接触  |  最大耗散缺口占最大摩擦耗散功率的比例',fontsize=15,fontweight='bold')
fig.text(.04,.034,'逐帧计算比例后取中位数，阴影为四分位区间。固定 60 帧，第 3 轮两帧分母为零，使用 58 对。',fontsize=10,color='#46566a')
fig.savefig(root/'curve.png',dpi=165)
