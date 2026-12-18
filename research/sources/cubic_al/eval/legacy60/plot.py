from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter,NullFormatter
d=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'font.size':11,'text.color':'#192f44','ytick.color':'#445c73','xtick.color':'#445c73','axes.labelcolor':'#445c73'})
fig,axs=plt.subplots(1,2,figsize=(12,4.5))
fig.subplots_adjust(left=.064,right=.984,top=.76,bottom=.20,wspace=.17)
fig.text(.035,.90,'原固定 60 帧   |   trial 力平衡残差（mN）',fontsize=16,weight='bold')
fig.text(.035,.822,'每帧从相同位置、速度和初始 trial 独立起跑。虚线标出原先的 15 轮预算，纵轴为对数刻度。',color='#496279')
for ax,q,title in zip(axs,[.5,.9],['中位数','P90']):
 for f,name,color,style in [('official05_50','官方 12/05','#396397','-'),('official08_50','官方 12/08','#739cc7','--'),('old','旧 FB500','#423e45','-'),('previous','上次内嵌摩擦','#c08247','--'),('embed','本次内嵌摩擦','#008575','-')]:
  a=pd.read_csv(d/(f+'.csv')).pivot(index='frame',columns='outer',values='rms_N' if f.startswith('official') else 'applied_rms_N')*1000
  assert a.shape==(60,51)
  ax.plot(a.quantile(q),color=color,lw=2 if style=='-' else 1.7,ls=style,label=name)
 ax.axvline(15,ls=':',color='#627888',lw=1.5)
 ax.set_title(title,fontsize=12,pad=6)
 ax.set_yscale('log');ax.set_xlim(0,50);ax.set_ylim(.55,1200)
 ax.set_yticks([1,3,10,30,100,300,1000]);ax.yaxis.set_major_formatter(ScalarFormatter());ax.yaxis.set_minor_formatter(NullFormatter())
 ax.set_xticks(range(0,51,5));ax.grid(axis='y',color='#dce5ec');ax.tick_params(which='both',length=0,pad=5)
fig.legend(*axs[0].get_legend_handles_labels(),ncol=5,loc='lower center',frameon=False,bbox_to_anchor=(.5,.005))
fig.savefig(d/'legacy60.png',dpi=150)
