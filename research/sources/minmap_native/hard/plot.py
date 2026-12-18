import pandas as pd, numpy as np
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',size=10)
fig,axs=plt.subplots(1,2,figsize=(11.4,4.4))
fig.subplots_adjust(left=.07,right=.98,bottom=.25,top=.85,wspace=.21)
summary=pd.read_csv('geometry_summary.csv')
for ax in axs:
 ax.spines[['top','right','left']].set_visible(False);ax.grid(axis='y',alpha=.2)
 ax.set_xticks([15,30,40,50]);ax.tick_params(length=0,pad=6)
 ax.set_xlabel('帧内迭代轮次',fontproperties=font)
axs[0].set_title('默认柔顺宽度 · 越过硬边界超过 1 μm 的帧数',fontproperties=font,loc='left')
axs[1].set_title('零柔顺宽度 · 每帧最大越界量的中位数（μm）',fontproperties=font,loc='left')
for k,name,col in [('M','MinMap','#046e78'),('FB','FB','#c6582f')]:
 v=summary[summary.method==k]
 axs[0].plot(v.j,v.over1,'o-',color=col,label='NeDO '+name)
 for suffix,method,style in [('', 'NeDO ', 'o-'),('pcg','PCG ','s--')]:
  y=summary[summary.method==k+'hard'+suffix]
  assert len(y)==4
  axs[1].semilogy(y.j,y.med,style,color=col,label=method+name)
v=summary[summary.method=='M50']
axs[0].plot(v.j,v.over1,'o-',color='#8766ad',label='NeDO MinMap 50')
axs[0].plot([15,30,40,50],[0]*4,'--',color='#616574',label='PCG FB / MinMap')
axs[0].set_ylim(-2,60)
axs[0].legend(frameon=False,prop=font,loc='upper right')
axs[1].legend(frameon=False,prop=font,loc='lower left',ncol=2,bbox_to_anchor=(0,1.07))
fig.subplots_adjust(top=.71)
axs[1].set_title('零柔顺宽度 · 每帧最大越界量的中位数（μm）',fontproperties=font,loc='left',pad=7)
fig.text(.06,.05,'同一批 60 帧 · trial 网格独立测距 · 碰撞半厚度已扣除 · PCG 每轮 20 次内迭代',fontproperties=font,color='#535e77')
fig.savefig('gap.png',dpi=145)
