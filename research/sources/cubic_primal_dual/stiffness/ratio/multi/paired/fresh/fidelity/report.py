import pandas as pd,numpy as np,zipfile
from matplotlib import pyplot as plt,font_manager as fm,ticker
from pathlib import Path
fm.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
colors=['#006F82','#6D569D','#2467BD','#C45526']
names=['官方 12-05','官方 12-08','自训三次 96×1','自训三次 hard']
folders=['cubic_05','cubic_08','cubic_w96d1','hard_hard_w96d1']
d=pd.concat([pd.read_csv(Path(folder)/(tag+'.csv')).assign(model=folder,tag=tag) for folder in folders for tag in ['frozen','real']])
def score(a):
 assert len(a)==15
 return pd.Series(dict(error=np.linalg.norm(a.delta)/np.linalg.norm(a.reference),repeat_error=np.linalg.norm(a['repeat'])/np.linalg.norm(a.reference),rnet=a.rnet.iloc[-1],rfit=a.rfit.iloc[-1],rel15=a.delta.iloc[-1]/a.reference.iloc[-1]))
s=d.groupby(['model','tag','group','frame']).apply(score,include_groups=False).reset_index()
s.to_csv('samples.csv',index=False)
p=s.groupby(['model','tag','group']).agg(med=('error','median'),p90=('error',lambda a:a.quantile(.9)),worst=('error','max'),passed=('error',lambda a:(a<=.05).sum()),repeat=('repeat_error','median'),rnet=('rnet','median'),rfit=('rfit','median'))
p.to_csv('summary.csv')
print(p.round(4).to_string())
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#bdccd5','text.color':'#17354f','xtick.color':'#17354f','ytick.color':'#17354f','axes.titlelocation':'left','axes.titlepad':10,'legend.frameon':False,'axes.axisbelow':True,'axes.grid':True,'grid.color':'#e4eaf0','grid.linewidth':.65,'ytick.major.size':0,'xtick.major.size':3})
fig,ax=plt.subplots(2,2,figsize=(12,7.6))
fig.subplots_adjust(left=.068,right=.976,top=.8,bottom=.12,hspace=.45,wspace=.2)
fig.text(.026,.925,'拟合 NeDO 的 15 轮轨迹',fontsize=17,weight='bold')
fig.text(.026,.866,'按每个权重单独拟合 109,534 个系数。A–C 使用同一版冻结模型。虚线为 5% 阈值，D 另列低运动量补标定结果。',color='#435f70')
a,b,c,e=ax.ravel()
for i,(folder,col,label) in enumerate(zip(folders,colors,names)):
 q=s[(s.model==folder)&(s.tag=='frozen')]
 x=np.sort(q[q.group=='extra'].error)
 a.step(100*x,np.arange(1,31)/30,color=col,label=label,lw=2,where='post')
 v=d[(d.model==folder)&(d.tag=='frozen')&(d.group=='extra')]
 b.plot(range(1,16),100*(v.delta/v.reference).groupby(v.step).median(),lw=2,color=col)
 y=q[q.group=='six']
 c.scatter(np.arange(6)+(i-1.5)*.14,100*y.error,s=37,color=col)
a.set_title('A    追加 30 帧  |  全程轨迹相对误差的累积分布',weight='bold')
a.axvline(5,ls='--',color='#48657d');a.set_xlim(1,5.3);a.set_ylim(0,1.06);a.yaxis.set_major_formatter(ticker.PercentFormatter(1,0));a.set_xlabel('误差阈值（%）')
b.set_title('B    追加 30 帧  |  累计位移相对误差中位数',weight='bold')
b.axhline(5,ls='--',color='#48657d');b.set_xticks([1,3,5,7,9,11,13,15]);b.set_xlim(1,15);b.set_ylim(0,5.6);b.set_xlabel('帧内迭代轮次')
c.set_title('C    旧 6 帧  |  各帧的全程轨迹相对误差',weight='bold')
c.set_xticks(range(6),y.frame);c.set_xlabel('帧号');c.set_yscale('log');c.set_ylim(1,70);c.set_yticks([1,2,5,10,20,50]);c.axhline(5,ls='--',color='#48657d')
for tag,col,label in [('frozen','#c45526','仅旋转帧标定'),('real','#415973','补充低运动量帧')]:
 q=s[(s.model==folders[-1])&(s.group=='six')&(s.tag==tag)]
 e.plot(np.arange(6),100*q.error,color=col,label=label,lw=2,marker='o')
e.set_title('D    三次 hard  |  低运动量补标定前后',weight='bold');e.set_xticks(range(6),q.frame);e.set_xlabel('帧号');e.legend(loc='upper right',fontsize=9)
e.axhline(5,ls='--',color='#48657d')
for ax in (b,c,e):ax.yaxis.set_major_formatter(ticker.PercentFormatter(100,0))
fig.legend(*a.get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.972,.974),ncol=4)
fig.text(.027,.025,'A、C、D 用实际累计位移序列的二范数差衡量全程拟合。B 逐轮统计。追加帧与原标定帧来自同一段旋转运动。',color='#435f70',fontsize=9)
fig.savefig('fit95.png',dpi=145)
