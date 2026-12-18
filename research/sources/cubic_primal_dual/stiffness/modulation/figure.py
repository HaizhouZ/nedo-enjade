import pandas as pd,numpy as np
from matplotlib import pyplot as plt, font_manager
font=font_manager.FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams.update({'font.size':10,'text.color':'#1b3252','axes.labelcolor':'#1b3252','xtick.color':'#304060','ytick.color':'#304060','axes.unicode_minus':False})
summary=pd.read_csv('summary.csv');released=pd.read_csv('release_summary.csv').query('iteration==20')
f,axes=plt.subplots(1,2,figsize=(10.6,4.5))
f.subplots_adjust(left=.085,right=.98,wspace=.23,bottom=.26,top=.76)
periods=[0,16,8,4,2]
colors=['#2456a4','#228782','#bb4f2d','#7f6388']
for (law,label),c in zip([('fb','原生 FB'),('normal','仅调 FB 法向'),('matched','增硬三次'),('soft','原三次')],colors):
 for ax,data,column in zip(axes,[summary,released],['post_applied_vsDC','applied_vsDC']):
  g=data[data.law==law].set_index('period')
  if len(g)==0:continue
  y=g.loc[periods,column].values
  ax.plot(range(5),(y-1)*100,'o-',lw=2,color=c,label=label,ms=5)
for i,ax in enumerate(axes):
 ax.axhline(0,color='#6a7587',ls=':',lw=1)
 ax.spines[['top','right']].set_visible(False)
 ax.spines[['bottom','left']].set_color('#9ba8b8')
 ax.set_xticks(range(5),['恒定','8 轮','4 轮','2 轮','每轮'],fontproperties=font)
 ax.set_xlabel('高低档切换间隔',fontproperties=font,fontsize=11,labelpad=7)
 ax.set_title(['切换期间，16 轮平均','恢复基准参数后，第 4 轮'][i],fontproperties=font,fontsize=12,pad=12)
 ax.grid(axis='y',alpha=.18)
 ax.set_ylim([(-10,33),(-28,12)][i])
axes[0].set_ylabel('相对恒定对照的力平衡残差变化（%）',fontproperties=font,fontsize=10.5)
f.text(.065,.925,'刚度切换测试     /     参数上下浮动 25%     ·     30 帧配对中位数',fontproperties=font,fontsize=14)
f.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False,prop=font)
f.savefig('frequency.png',dpi=160)
