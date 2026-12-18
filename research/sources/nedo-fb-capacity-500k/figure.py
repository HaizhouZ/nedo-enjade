"""Compare solver residuals and lengths of independent rollouts."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from report import root,dirs
import numpy as np
t=pd.read_csv(root/'final/trial.csv')
roll=pd.read_csv(root/'all_rollouts.csv')
palette=['#008982','#243e62','#cb641f','#6b4ea7','#a83560']
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.unicode_minus':False,'text.color':'#162841','axes.labelcolor':'#36455e','xtick.color':'#38506a','ytick.color':'#38506a'})
fig=plt.figure(figsize=(12,8.5))
fig.text(.05,.94,'NeDO 双头容量消融   /   50 万步',weight='bold',fontsize=19)
fig.text(.05,.897,'五层布旋转球    ·    每帧 15 轮    ·    相同 SOC-FB、初始状态和种子    ·    无额外线搜索',color='#475d76')
labels=[k[1:].replace('d',' × ') for k in dirs]
a=fig.add_axes([.08,.54,.89,.258])
for j,k in enumerate(dirs):
    r=t[(t.arm==k+'_500000')&(t.j==15)].set_index('frame')
    y=r.rms_N.where(r.valid==1)*1000
    a.plot(y.index,y,color=palette[j],lw=1.6,marker='.',ms=5,label=labels[j])
a.set_yscale('log')
a.set_xlim(600,1100);a.grid(axis='y',alpha=.24);a.set_ylabel('力残差 RMS (mN，对数轴)');a.tick_params(length=0)
a.set_xticks(np.arange(605,1096,70));a.set_xlabel('起点帧号')
a.legend(ncol=5,frameon=False,loc='lower right',bbox_to_anchor=(1.02,1.02),columnspacing=1.0,fontsize=10)
fig.text(.05,.832,'同一帧初状态分叉，使用全局 RMS',weight='bold',fontsize=12)
for i,which in enumerate(['global','mix']):
    a=fig.add_axes([.10+i*.48,.13,.375,.244])
    subset=roll[(roll.step==500000)&(roll.rms==which)].set_index('model').loc[list(dirs)]
    a.set_title(['连续仿真    /    全局 RMS','连续仿真    /    50% 混合 RMS'][i],loc='left',weight='bold',fontsize=12,pad=13)
    a.set_xlim(600,2000);a.set_ylim(4.6,-.6);a.set_yticks(range(5),labels);a.set_xticks([600,900,1200,1500,1800]);a.set_xlabel('帧号');a.tick_params(length=0)
    a.axvline(1200,color='#91a4b8',ls='--',zorder=-1)
    for j,r in enumerate(subset.itertuples()):
        a.barh(j,r.last-600,left=600,height=.42,color=palette[j])
        a.text(r.last+20,j,'完成' if r.completed else str(r.last),va='center',fontsize=10)
fig.text(.05,.036,'下图从第 600 帧启动，虚线对应第 1200 帧停转。条末数字为首次失败帧，完成表示跑至第 1800 帧。',fontsize=10,color='#475d76')
fig.savefig(root/'capacity.png',dpi=130)
