from pathlib import Path
import numpy as np,pandas as pd,json
from matplotlib import pyplot as plt,font_manager as fm,ticker
from rules import models,held
rows=[]
for model in models:
 for s in held:
  for i in range(27):
   sample=json.load(open(f'p{model}_{s}/{i:02}.json'))
   target=json.load(open(f'r{model}_{s}/{i:02}.json'))
   assert all(sample[k]==target[k] for k in ['src','path','frame','physics'])
   for z in sample['rows']:
    rows.append(dict(key=100*s+i,scene=sample['src'],model=model,name=z['alg'].split('/')[-1],step=z['step'],ok=z['ok'],post=z.get('post',np.nan),xgap=z.get('xgap',np.nan),xnet=z.get('xnet',np.nan)))
x=pd.DataFrame(rows)
assert x[x.name=='base'].ok.all()
x.to_csv('replay.csv',index=False)
s=x.groupby(['model','name','key']).apply(lambda y:np.linalg.norm(y.xgap)/np.linalg.norm(y.xnet) if len(y)==15 and y.ok.all() else np.inf,include_groups=False).rename('error').reset_index()
s.to_csv('pathfit.csv',index=False)
print(s.groupby(['model','name']).error.agg(median='median',p90=lambda y:y.quantile(.9,interpolation='nearest'),failed=lambda v:(v==np.inf).sum()).round(3))
print(x[(x.step==15)&x.ok].groupby(['model','name']).post.median().round(4))
fm.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
ink='#172f49';colors=['#155eaf','#008577','#c45514']
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#bdccd5','text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'axes.titlelocation':'left','axes.titlepad':10,'legend.frameon':False,'axes.axisbelow':True,'axes.grid':True,'grid.color':'#e4eaf0','grid.linewidth':.65,'ytick.major.size':0,'xtick.major.size':3})
fig,aa=plt.subplots(2,2,figsize=(12,7.7));fig.subplots_adjust(left=.075,right=.973,top=.82,bottom=.10,hspace=.46,wspace=.22)
fig.text(.029,.928,'同一套规则，分别拟合官方权重与 FB500',fontsize=17,weight='bold')
fig.text(.03,.886,'上排逐轮用真实输出求最优系数。下排系数只在标定样本上拟合，留出测试全程固定。',color='#456178')
q=pd.read_csv('qfit.csv');r=pd.read_csv('rules.csv',dtype={'model':str});f=pd.read_csv('fb50.csv',dtype={'model':str})
a,b,c,e=aa.ravel()
def bars(ax,labels,vals,i,col):
 u=np.arange(len(labels))+.255*(i-1)
 ax.bar(u,vals,width=.237,color=col)
 ax.set_xticks(np.arange(len(labels)),labels)
 ax.yaxis.set_major_formatter(ticker.PercentFormatter(1,0));ax.grid(axis='x',visible=False)
for i,(m,v,label,col) in enumerate(zip(models,['official05','official08','FB500'],['官方 12-05','官方 12-08','FB500'],colors)):
 bars(a,['Jacobi','加动量','再加邻居'],q[q.model==v].groupby('terms').oracle.mean().values,i,col)
 ff=f[f.model==m]
 b.plot(np.arange(1,51),ff.groupby('step').block.mean(),color=col,label=label,lw=2)
 bars(c,['Block Jacobi','加动量','自适应图规则','自适应软裁剪'],r[r.model==m].set_index('name').loc[['Block','BlockHB','adaptiveGraph','adaptiveClip']].fixed.values,i,col)
 vals=np.sort(s[(s.model==m)&(s.name=='BlockHB')].error.to_numpy())
 print(m,'path extremes',vals[[0,53,-1]])
 e.step(vals,np.arange(1,109)/108,color=col,lw=2,where='post')
fig.legend(*b.get_legend_handles_labels(),ncol=3,bbox_to_anchor=(.975,.977),loc='upper right')
for ax in [a,b,c,e]:
 ax.set_ylim(0,1 if ax==e else .85 if ax==a else .63 if ax==b else .49)
 ax.yaxis.set_major_formatter(ticker.PercentFormatter(1,0))
a.set_title('二次系统  |  逐轮拟合解释的更新平方占比（A 范数）',weight='bold')
b.set_title('FB  |  Block Jacobi 逐轮拟合解释的占比（欧氏范数）',weight='bold');b.set_xlabel('迭代轮数');b.set_xlim(1,50)
c.set_title('FB  |  固定系数在留出集解释的占比（前 15 轮）',weight='bold')
e.set_title('FB  |  Block Jacobi 加动量独立推进 15 轮',weight='bold')
e.set_xlabel('全程位置轨迹相对误差');e.set_ylabel('低于阈值的样本占比');e.xaxis.set_major_formatter(ticker.PercentFormatter(1,0))
fig.text(.025,.018,'二次系统使用三角网格，条件数 100、1000、10000。FB 使用 54 个状态标定，另 108 个状态测试。两种系统的百分比只在各自图内比较。',fontsize=9)
fig.savefig('paired.png',dpi=150)
fig,axes=plt.subplots(2,3,figsize=(12,6.8),sharex=True)
fig.subplots_adjust(left=.065,right=.98,top=.805,bottom=.125,hspace=.32,wspace=.20)
fig.text(.026,.93,'固定系数能否复现各个 checkpoint 的轨迹？',fontsize=16,weight='bold')
fig.text(.026,.875,'相同的 108 个 FB 留出状态。上排对比力残差，中位数曲线。下排对比从轮初到当前的累计位移差，阴影为 P10–P90。',color='#456178')
for j,(m,title) in enumerate(zip(models,['官方 12-05','官方 12-08','FB500'])):
 top,low=axes[:,j];top.set_title(title,weight='bold')
 for name,label,col in [('base','原网络',colors[0]),('BlockHB','Block Jacobi + 动量',colors[2]),('adaptiveGraph','自适应图规则',colors[1])]:
  v=x[(x.model==m)&(x.name==name)]
  assert len(v)==1620 and v.ok.all()
  top.plot(range(1,16),v.groupby('step').post.median(),color=col,label=label,lw=2)
  if name!='base':
   q=(v.xgap/v.xnet).groupby(v.step).quantile([.1,.5,.9]).unstack()
   low.plot(q.index,q[.5],color=col,lw=2)
   low.fill_between(q.index,q[.1],q[.9],color=col,alpha=.12)
 top.set_yscale('log');top.set_ylim(1,2e3);low.set_ylim(0,4.25);low.yaxis.set_major_formatter(ticker.PercentFormatter(1,0));low.set_xticks([1,5,10,15]);low.set_xlabel('迭代轮次')
 if j==0:top.set_ylabel('力残差 / mN');low.set_ylabel('累计位移相对差')
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.99,.99),ncol=3)
fig.savefig('trajectories.png',dpi=140)
