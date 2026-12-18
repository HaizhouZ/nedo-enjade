from rank import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties,fontManager
measure('test')
font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc';fontManager.addfont(font)
plt.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'font.size':10.5,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#b1bfca','text.color':'#173650','xtick.color':'#526377','ytick.color':'#526377'})
fig,axs=plt.subplots(1,2,figsize=(11.8,4.8))
fig.subplots_adjust(left=.073,right=.984,top=.765,bottom=.165,wspace=.21)
fig.text(.025,.92,'显式更新规则与 NeDO 的独立回放',size=17,weight='bold')
fig.text(.026,.841,'旋转球五层布 · 30 个留出帧 · 力平衡残差中位数 · 双对数坐标 · 颜色带为无轮次规则的 P10–P90',size=10)
out=[]
for ax,t,title in zip(axs,['fb','prox'],['FB','近端三次']):
 base=pd.read_csv('baseline_'+t+'.csv',index_col=0)
 base.columns=[int(float(c)) for c in base.columns]
 steps=[1,3,5,10,15,30,50,100,150,200]
 names=json.loads(Path('selection.json').read_text())[t]
 for name,label,color in zip(['NeDO']+names,['NeDO','分阶段规则','无轮次规则','无轮次规则（对照）'],['#142c61','#bf5d21','#008076','#888888']):
  if name=='NeDO':r=base[steps]
  else:r=pd.read_csv('roll/test_'+t+'_'+name+'.csv').pivot(index='frame',columns='j',values='R').reindex(columns=steps)
  for j in steps:
   z=r[j]
   out.append([t,name,j,z.count(),z.median(),z.quantile(.1),z.quantile(.9),np.median(z/base[j]),(z<base[j]).sum()])
  if name==names[-1] or r.isna().any().any():continue
  if name==names[1]:ax.fill_between(steps,r.quantile(.1),r.quantile(.9),color=color,alpha=.10)
  ax.loglog(steps,r.median(),label=label,lw=2,marker='o',ms=3.7,color=color)
 ax.grid(True,alpha=.20);ax.set_title(title,loc='left',fontsize=13);ax.set_xlabel('迭代轮次')
 ax.set_xticks([1,3,5,10,15,30,50,100,200],labels=[1,3,5,10,15,30,50,100,200])
 ax.legend(loc='best',frameon=False,fontsize=9)
axs[0].set_ylabel('残差 (mN)')
fig.savefig('comparison.png',dpi=155)
df=pd.DataFrame(out,columns='tag name j n median p10 p90 ratio wins'.split())
df.to_csv('results.csv',index=False)
print(df[df.j.isin([15,200])].round(3).to_string(index=False))
