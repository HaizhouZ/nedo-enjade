from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent
mpl.rcParams.update({'font.family':'Noto Serif CJK JP','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#cbd5e1','text.color':'#162d44','axes.labelcolor':'#162d44','xtick.color':'#475569','ytick.color':'#475569'})
fig,ax=plt.subplots(2,2,figsize=(11,7.8))
fig.subplots_adjust(left=.095,right=.967,top=.805,bottom=.112,hspace=.46,wspace=.26)
modes={'replay':('原版','#184e85'),'scale':('仅尺度头抹平','#299b81'),'direction':('仅方向头抹平','#9869b9'),'within':('双头均抹平','#d44821')}
for j,v in enumerate(['05','08']):
 for s,(label,c) in modes.items():
    g=np.load(p/f'fixed_{v}_{s}/end15.npz')['metrics'][:,:,0]
    a=ax[0,j]
    a.semilogy(range(16),np.median(g,axis=0),label=label,lw=2,color=c)
    dyn='control' if s=='replay' else s
    b=ax[1,j]
    phi=np.load(p/f'{v}_{dyn}/metrics.npz')['phi'].mean(1)
    b.plot(range(601),phi,lw=2,color=c)
 a.set_title('官方权重 12-'+v,loc='left',weight='bold')
 a.set_xticks([0,3,6,9,12,15])
 a.set_xlabel('已执行轮数')
 a.set_ylim(.075,15)
 b.set_ylim(0,340)
 b.set_xlabel('旋转开始后经过的帧数')
 for x in [a,b]:
    x.set_axisbelow(True)
    x.grid(axis='y',alpha=.2)
    x.margins(x=.01)
ax[0,0].set_ylabel('全场梯度 L2 范数中位数')
ax[1,0].set_ylabel('五层平均跟转角 (°)')
fig.text(.04,.951,'抹平帧内两轮梯度的大小比例后，收敛和跟转都变差',fontsize=17,weight='bold')
fig.text(.04,.905,'上排每帧从同一起点分别执行 15 轮，统计 60 帧。下排从第 600 帧起连续推进，展示第一组轨迹。',fontsize=11)
fig.legend(*ax[0,0].get_legend_handles_labels(),loc='upper left',bbox_to_anchor=(.031,.892),ncol=4,frameon=False)
fig.text(.04,.022,'两份权重均用官方三次接触、DAT 和原始网络参数。第 2–15 轮只调整历史梯度的幅值，物理力保持原定义。',fontsize=10)
fig.savefig(p/'feedback.png',dpi=160)
