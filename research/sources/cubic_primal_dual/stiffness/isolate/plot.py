from matplotlib import pyplot as plt,font_manager
import pandas as pd,numpy as np
fnt=font_manager.FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams.update({'axes.unicode_minus':False,'text.color':'#152c47','axes.labelcolor':'#334960','xtick.color':'#36485c','ytick.color':'#36485c'})
f,axes=plt.subplots(1,2,figsize=(11,4.9))
f.subplots_adjust(top=.76,bottom=.29,left=.08,right=.97,wspace=.23)
for j,ax in enumerate(axes):
 ax.spines[['right','top']].set_visible(False)
 ax.spines[['bottom','left']].set_color('#b8c4ce')
 ax.grid(axis='y',alpha=.2)
 ax.axhline(0,color='#83909e',ls=':',lw=1)
 ax.set_xticks(range(5),['恒定','8 轮','4 轮','2 轮','每轮'],fontproperties=fnt)
 ax.set_xlabel('高低档切换间隔',fontproperties=fnt,fontsize=11,labelpad=6)
 ax.set_title(['直接改变法向回代刚度','拆分 FB 法向参数变化带来的影响'][j],fontproperties=fnt,fontsize=12,pad=11)
 ax.set_ylabel('力平衡残差变化（%）',fontproperties=fnt,fontsize=11)
 for pref,key,title,color in ([('','fb','FB ±25%','#155699'),('small_','fb','FB ±10%','#63a0d3'),('','matched','增硬三次 ±25%','#c25522'),('','soft','原三次 ±25%','#168276')] if j==0 else [('split_','force','只换力','#994d88'),('split_','normalK','只换法向刚度','#155699'),('split_','joint','力和法向刚度','#c25522'),('split_','full','力和整个接触块','#168276')]):
  table=pd.read_csv(pref+'summary.csv').set_index(['law','period'])
  y=table.loc[key].loc[[0,16,8,4,2]]
  ax.plot(range(5),y.applied_pct,'o-',lw=2.1,ms=4.6,label=title,color=color)
 ax.legend(ncols=2,loc='upper center',bbox_to_anchor=(.5,-.23),frameon=False,prop=fnt)
f.text(.06,.928,'旋转球   /   刚度与接触力的分离实验     ·     16 轮平均残差，30 帧配对中位数',fontproperties=fnt,fontsize=14)
f.savefig('separation.png',dpi=165)
