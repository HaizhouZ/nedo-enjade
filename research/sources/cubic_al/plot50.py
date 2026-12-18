from compare50 import *
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import NullFormatter
font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams.update({'font.family':font.get_name(),'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'font.size':11,'text.color':'#192f44','ytick.color':'#445c73','xtick.color':'#445c73','axes.labelcolor':'#445c73'})
fig,axs=plt.subplots(1,2,figsize=(12.5,4.8))
fig.subplots_adjust(left=.068,right=.98,top=.76,bottom=.19,wspace=.16)
fig.text(.035,.91,'旋转球   |   三次 proximity 的力平衡收敛',weight='bold',fontsize=17)
fig.text(.035,.838,'相同 30 帧、相同初始位置和速度，逐帧除以第 15 轮残差后取中位数。纵轴为对数刻度。',color='#455e75')
for ax,suffix,title in zip(axs,['','_high'],['低刚度三次 proximity','高刚度三次 proximity']):
 ax.set_title(title,fontsize=13,pad=8)
 for key,name,color,sty in [('05','官方 12/05','#36668d','-'),('08','官方 12/08','#739cc7','--'),('FB','旧 FB','#787574','--'),('FB+emb','FB 法向 + 内嵌摩擦','#964bc1',':'),('AL+FB' if not suffix else 'high+FB','三次 + FB 摩擦','#cf591e','-'),('AL+emb' if not suffix else 'high+emb','三次 + 内嵌摩擦','#008575','-')]:
  r=z[key].div(z[key][15],axis=0).median().loc[15:50]
  ax.plot(r.index,r,lw=2.1,ls=sty,c=color,label=name)
  print(title,key,r.min(),r.max())
 ax.set_yscale('log');ax.set_ylim(.055,1.75);ax.set_xlim(15,50)
 ax.set_yticks([.06,.1,.2,.3,.5,1,1.5],['6%','10%','20%','30%','50%','100%','150%']);ax.yaxis.set_minor_formatter(NullFormatter())
 ax.set_xticks(range(15,51,5));ax.grid(axis='y',color='#dce5ec');ax.tick_params(which='both',length=0,pad=5)
fig.legend(*axs[0].get_legend_handles_labels(),ncol=6,columnspacing=1.2,loc='lower center',frameon=False,bbox_to_anchor=(.5,.005))
fig.savefig(p/'eval/contraction50.png',dpi=148)
