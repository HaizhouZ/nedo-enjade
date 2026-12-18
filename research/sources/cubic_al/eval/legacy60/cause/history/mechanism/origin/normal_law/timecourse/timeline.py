from matched import *
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams['axes.unicode_minus']=False
from pathlib import Path
x=pd.concat([fixed(t) for t in ['two','four']])
x=x[x.early].copy()
x['strong']=x.by50*x.back
x['soft']=(x.over&~x.by50)*x.back
x['rest']=(~x.over)*x.back
x['fullpost']=x.postXYZ>0
x['zpost']=x.postZ>0
x['strongpositive']=x.by50&(x.back>0)
print(x.groupby('law')[['by50','strongpositive','over','xyz','back','strong','soft','rest']].mean().T.to_string())
print(x.groupby('law')[['by50','strongpositive','over']].sum())
print('Error',abs(x.predicted-x.back).max())
x.groupby(['ck','law'])[['by50','strongpositive','over','xyz','back','strong','soft','rest']].mean().to_csv('grad_contribution.csv')
u=pd.read_csv('all_checkpoints.csv')
r=pd.read_csv('../../../../gain_history.csv').set_index('step')
fig,axes=plt.subplots(3,1,figsize=(10,7.4),sharex=True)
for ax,title,metric in zip(axes,['竖直步走到 50% 时已过冲的比例','竖直尺度头的平均反传梯度（正值推动缩小）','同一批旋转球输入上的第 3 轮竖直尺度倍率'],['by50','back','scale']):
 for k,color,name in [('F','#bd4624','FB'),('C','#11649E','三次')]:
  v=u[u.law==k].set_index('ck')[metric] if metric!='scale' else r[k]
  if metric=='by50':v=v*100
  ax.plot(v.index/10000,v,lw=1.8,color=color,label=name)
 ax.set_title(title,loc='left',fontproperties=font,fontsize=12,pad=8)
 ax.axvspan(6,7,alpha=.10,color='black',lw=0)
 if metric=='back': ax.axhline(0,color='#616775',lw=.9,ls='--')
 if metric=='scale': ax.axhline(1,color='#616775',lw=.9,ls='--')
 ax.grid(axis='y',alpha=.18)
 ax.spines[['top','right','left']].set_visible(False)
 ax.tick_params(length=0,pad=6)
axes[0].yaxis.set_major_formatter('{x:.0f}%')
axes[0].legend(prop=font,loc='upper right',ncol=2,frameon=False,bbox_to_anchor=(1,1.26))
axes[-1].set_xticks([1,5,10,15,20,25,30,35,40,45,50]);axes[-1].set_xlim(1,50)
axes[-1].set_xlabel('训练步数（万）',fontproperties=font)
fig.subplots_adjust(top=.92,bottom=.12,left=.085,right=.97,hspace=.45)
fig.text(.085,.02,'上两图为固定双层和四层布训练样本回放，第 2–5 轮。灰带标出 6 万至 7 万步。每条线表示 50 个存档。',fontproperties=font,fontsize=10,color='#425365')
plt.savefig('timeline.png',dpi=135)
