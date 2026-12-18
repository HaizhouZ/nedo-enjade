import numpy as np,pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties,fontManager
font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc';fontManager.addfont(font)
plt.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#becad4','text.color':'#193346','xtick.color':'#425667','ytick.color':'#425667'})
D=Path(__file__).resolve().parent
details=[]
def evaluate(t,name,coef,h,r,guard):
 assert r.shape[0]==30
 for j in [1,2,3,5,10,15,30,50,100,150,200]:
  if j not in r or j>h:continue
  z=r[j]
  details.append(dict(contact=t,template=name,coef=coef,horizon=h,j=j,complete=z.notna().sum(),guard_total=guard,median=z.median(),p10=z.quantile(.1),p90=z.quantile(.9)))
for tag in ['fb','prox']:
 a=pd.read_csv(D.parent/'rate'/(tag+'.csv')).pivot(index='frame',columns='outer',values='rms_N')*1000
 evaluate(tag,'NeDO','net',200,a,0)
 for f in D.glob(tag+'_*_*.csv'):
  _,name,coef,h=f.stem.split('_')
  b=pd.read_csv(f)
  r=b.pivot(index='frame',columns='j',values='residual_mN')
  evaluate(tag,name,coef,int(h),r,(b.status=='guard').sum())
b=pd.DataFrame(details)
b.to_csv(D/'rollout.csv',index=False)
print(b[(b.horizon==200)&b.j.isin([5,15,50,100,200])].pivot(index=['contact','template','coef'],columns='j',values='median').round(3).to_string())
print(b[(b.j==15)&(b.complete<30)].to_string(index=False))
fig,axs=plt.subplots(1,2,figsize=(11.4,4.5))
fig.subplots_adjust(left=.073,right=.98,top=.76,bottom=.19,wspace=.21)
fig.text(.025,.918,'同一批留出帧  /  拟合的更新规则独立推进 200 轮',size=16,weight='bold')
fig.text(.027,.842,'30 帧力平衡残差中位数，单位 mN。横纵轴均为对数。每个模板用自己的历史推进。',size=10)
for ax,t,title in zip(axs,['fb','prox'],['FB','近端三次']):
 records=b[(b.contact==t)&(b.horizon==200)]
 for name,coef,label,color,ls in [('NeDO','net','NeDO','#12619c','-'),('HB' if t=='fb' else 'graphJac','fixed','固定重球法' if t=='fb' else '固定图 Jacobi + 动量','#cf5320','-'),('gLocalHB','fixed','固定局部缩放 + 邻居动量','#80934c','-'),('gLocalHB','step','按轮局部缩放 + 邻居动量','#80934c','--'),('graphJac','step','按轮图 Jacobi + 动量','#7752a5','--')]:
  v=records[(records.template==name)&(records.coef==coef)&(records.complete==30)]
  if len(v)!=11:continue
  ax.loglog(v.j,v['median'],label=label,lw=2.4 if name=='NeDO' else 1.6,marker='.',ms=5,ls=ls,color=color)
 ax.set_xticks([1,3,5,10,15,30,50,100,200],labels=[1,3,5,10,15,30,50,100,200])
 ax.grid(True,alpha=.22);ax.set_xlabel('迭代轮次');ax.set_title(title,loc='left',fontsize=13,pad=6)
 ax.legend(frameon=False,fontsize=8,loc='best')
axs[0].set_ylabel('mN')
fig.savefig(D/'rollout.png',dpi=150)
