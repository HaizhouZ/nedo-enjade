from pathlib import Path
import pandas as pd,numpy as np,json
from matplotlib import pyplot as plt,font_manager as fm,ticker
from models import paths,allpaths
fm.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
ink='#18324d';blue='#175baa';teal='#008477';orange='#c04916';gray='#6b7687';gold='#955c0e'
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#bdccd5','text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'axes.titlelocation':'left','axes.titlepad':10,'legend.frameon':False,'axes.axisbelow':True,'axes.grid':True,'grid.color':'#e4eaf0','grid.linewidth':.65,'ytick.major.size':0,'xtick.major.size':3})
def read(n):return pd.read_csv(n+'.csv',dtype={'model':str,'weight':str})
def many(law):
 y=pd.concat([read(law+p+'_paths') for p in ('','mix')])
 assert len(y)==9000 and np.isfinite(y[['rfit','rnet','diff','net']]).all().all()
 a=y.groupby(['weight','frame','rule']).apply(lambda t:np.linalg.norm(t['diff'])/np.linalg.norm(t.net),include_groups=False).rename('error').reset_index()
 a.to_csv(law+'_errors.csv',index=False)
 print(law,a.groupby(['weight','rule']).error.median().unstack().round(3))
 return y
h=many('hard');c=many('cubic')
s=read('sphere');f=read('common');q=read('qfit');u=read('qsteps').query('seed>=8')
fig,aa=plt.subplots(2,2,figsize=(12.5,8))
fig.subplots_adjust(left=.066,right=.973,top=.813,bottom=.115,hspace=.47,wspace=.22)
fig.text(.023,.93,'三次 hard   /   拟合方向与复现轨迹',fontsize=18,weight='bold')
fig.text(.025,.879,'同一份 hard 96×1 权重。左上是三角网格二次系统，其余为触发对数屏障的原生 hard 旋转球，30 帧标定、30 帧留出。',color=gray)
a,b,g,e=aa.ravel()
for key,col,title in [('hard_w96d1',orange,'三次 hard'),('w96d1',blue,'普通三次'),('w96d2',teal,'普通三次 96×2')]:
 y=u[u.model==key].groupby('step').energy.median()
 a.plot(y.index,y,color=col,lw=1.8,label=title)
a.set_yscale('log');a.set_xlim(1,30);a.set_xticks([1,5,10,15,20,25,30]);a.axhline(1,color=gray,ls=':',lw=1)
a.legend(ncol=1,loc='lower left',fontsize=9)
a.set_title('A    二次系统  |  剩余能量 / 初始能量（中位数）',weight='bold')
order=['Jacobi','JacobiHB','adaptiveGraph','mix']
nm=['Jacobi','加上轮位移','自适应图规则','混合图规则']
for i,(key,name,col) in enumerate([('fixed','固定系数',blue),('oracle','逐轮最优',teal)]):
 y=s.query('law=="active_hard" and model=="hard_w96d1"').set_index('rule').loc[order,key]
 bars=b.bar(np.arange(4)+(i-.5)*.35,y,width=.33,color=col,label=name)
 b.bar_label(bars,labels=[f'{v:.1%}' for v in y],padding=3,fontsize=9)
b.set_ylim(0,.94);b.yaxis.set_major_formatter(ticker.PercentFormatter(1,0));b.set_xticks(range(4),nm)
b.set_title('B    同状态  |  解释的 NeDO 更新平方占比',weight='bold');b.legend(ncol=2,fontsize=9,loc='upper left')
h=h[h.weight=='hard_w96d1']
for j,(name,title,col) in enumerate(zip(order,nm,[gray,blue,teal,gold])):
 y=h[h.rule==name]
 if not j:g.plot(range(1,16),y.groupby('step').rnet.median(),label='网络',color=orange,lw=2.5)
 g.plot(range(1,16),y.groupby('step').rfit.median(),color=col,lw=1.8,label=title)
 if name!='adaptiveGraph':
  z=(y['diff']/y.net).groupby(y.step).quantile([.1,.5,.9]).unstack()
  e.plot(z.index,z[.5],color=col,label=title,lw=2)
  e.fill_between(z.index,z[.1],z[.9],color=col,alpha=.12)
g.set_title('C    独立推进  |  力残差中位数（mN）',weight='bold')
g.set_yscale('log');g.legend(ncol=2,fontsize=8,loc='best',frameon=True,edgecolor='none')
e.set_title('D    独立推进  |  累计位移相对误差',weight='bold');e.set_ylim(bottom=0);e.yaxis.set_major_formatter(ticker.PercentFormatter(1,0));e.legend(fontsize=9,ncol=3)
for ax in [g,e]:ax.set_xticks([1,3,5,7,9,11,13,15]);ax.set_xlim(1,15);ax.set_xlabel('帧内迭代轮数')
fig.text(.027,.025,'B 逐轮最优使用真实输出拟合，C 和 D 全程固定系数，各规则独立推进。D 对比实际 trial 位置，曲线为中位数，阴影为 P10–P90。',color=gray,fontsize=9)
fig.savefig('hard_fit.png',dpi=140)
keys=['05','08','w64d1','w96d1','hard_w96d1','w128d1','w96d2','w128d2','dual','fb','prox','embedFB','embedProx','embedDirect']
labels=['官方 12-05','官方 12-08','三次 64×1','三次 96×1','三次 hard 96×1','三次 128×1','三次 96×2','三次 128×2','三次双状态','FB500','近端三次','FB + 内嵌摩擦','近端三次 + 内嵌摩擦','直接三次 + 内嵌摩擦']
fig,aa=plt.subplots(1,3,figsize=(12.5,7.7),sharey=True)
fig.subplots_adjust(left=.175,right=.985,top=.78,bottom=.115,wspace=.13)
fig.text(.026,.926,'14 份权重  /  同状态方向拟合',fontsize=18,weight='bold')
fig.text(.026,.875,'横轴为每轮用真实提议拟合后能解释的位移平方占比。只在同一列内比较。',color=gray)
table={}
for i,(ax,df,title) in enumerate(zip(aa,[q.groupby(['model','terms']).oracle.mean().unstack(),s.query('law=="six_cubic"').pivot(index='model',columns='rule',values='oracle')[['Jacobi','JacobiHB','graphJac']],f.pivot(index='model',columns='rule',values='oracle')[['Jacobi','JacobiHB','graphJac']]],['二次系统 · A 范数','普通三次 · 6 帧','原生 FB · 108 个状态'])):
 v=df.loc[keys].values
 y=np.arange(len(v));ax.set_title(title,weight='bold',fontsize=12)
 ax.axhspan(3.5,4.5,color='#fff0de',zorder=-2)
 ax.hlines(y,v[:,0],v[:,2],color='#adbaca',lw=2)
 for j,(col,lab) in enumerate(zip([blue,orange,teal],['Jacobi','再加上轮位移','再加一跳邻居'])):
  ax.scatter(v[:,j],y,s=45,color=col,label=lab,zorder=4-j)
  table[title+lab]=v[:,j]
 ax.set_xlim(.15,.9);ax.set_xticks([.2,.4,.6,.8]);ax.xaxis.set_major_formatter(ticker.PercentFormatter(1,0))
 ax.set_yticks(y,labels)
aa[0].invert_yaxis()
fig.legend(*aa[0].get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.98,.967),ncol=3)
fig.text(.025,.037,'中列和右列分别使用相同的接触律互换权重，均为前 15 轮欧氏度量。三次 hard 权重在自己的硬接触下的结果另见专项图。',color=gray,fontsize=9)
fig.savefig('all_fit.png',dpi=140)
pd.DataFrame(table,index=keys).to_csv('summary.csv')
