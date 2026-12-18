from matplotlib import pyplot as plt, font_manager
from matplotlib.ticker import FuncFormatter
import pandas as pd,numpy as np
font=font_manager.FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams.update({'font.size':10,'text.color':'#172941','axes.labelcolor':'#2f475c','ytick.color':'#405970','xtick.color':'#405970','axes.unicode_minus':False})
f,aa=plt.subplots(1,3,figsize=(13,4.7))
f.subplots_adjust(left=.062,right=.979,bottom=.245,top=.76,wspace=.31)
colors={'fb':'#3155a5','matched':'#c64b22','soft':'#008573'}
labels={'fb':'原生 FB','matched':'增硬三次','soft':'原三次'}
z=pd.read_csv('response_summary.csv').query('j==14 and amp==1 and kind=="z" and mode>=0 and mode<=50')
r=pd.read_csv('rollout_summary.csv')
for key,color in colors.items():
 a=z[z.law==key]
 aa[0].plot(a['mode'],a.total,'o-',lw=2,ms=4,label=labels[key],color=color)
 b=r[(r.law==key)&(r.j==1)&r['mode'].str.startswith('layer')]
 aa[1].plot(range(5),b.total,'o-',lw=2,ms=5,color=color)
 c=r[(r.law==key)&(r['mode']=='layer4')&(r.j<=5)]
 aa[2].plot(c.j,c.total,'o-',lw=2,ms=4,color=color)
aa[2].plot(range(6),r.query("law=='fb' and mode=='layer4' and j<=5").projection,'--',lw=2,color=colors['fb'],label='FB 原方向投影')
for i,ax in enumerate(aa):
 ax.axhline(1,color='#5b6a77',ls=':',lw=1.25)
 ax.set_xticks([[0,8,16,24,32,40,50],range(5),range(6)][i])
 ax.set_ylim([(.7,1.09),(.7,1.35),(0,4.2)][i])
 ax.grid(axis='y',alpha=.2)
 ax.spines[['top','right']].set_visible(False)
 ax.spines[['left','bottom']].set_color('#acb9c5')
 ax.set_xlabel(['布面波数（半波个数）','层间模式（0 同向，4 交替）','加入扰动后的迭代轮次'][i],fontproperties=font,fontsize=11,labelpad=8)
 ax.set_title(['布面竖直波动 · 一轮','各层整体升降 · 一轮','层间模式 4 · 连续五轮'][i],fontproperties=font,fontsize=13,pad=12)
aa[0].set_ylabel('全场位移差 / 初始位移差',fontproperties=font,fontsize=11)
f.text(.061,.925,'旋转球   /   空间频率响应     ·     第 14 轮后加入 ±1 μm 扰动     ·     30 帧中位数',fontproperties=font,fontsize=15)
handles,ls=aa[0].get_legend_handles_labels()
h2,l2=aa[2].get_legend_handles_labels()
f.legend(handles+h2,ls+l2,loc='lower center',bbox_to_anchor=(.5,.005),frameon=False,ncol=4,prop=font)
f.savefig('frequency.png',dpi=160)
