from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
p=Path(__file__).resolve().parent
fp=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
fig,axs=plt.subplots(1,3,figsize=(11,3.9),sharey=True)
out=[]
for sc,ax in zip([25,100,400],axs):
 for alg,col,label in [('net','#11669a','NeDO FB500'),('rule','#cf521c','固定规则')]:
  d=pd.read_csv(p/f'{alg}{sc}.csv')
  assert (d.status=='ok').all() and len(d)==360
  r=d.pivot(index='frame',columns='j',values='mN')
  assert r.index.tolist()==list(range(615,1200,20)) and not r.isna().any().any()
  if alg=='net': base=r
  else: print(sc,'rule better than net at 15,200', (r[[15,200]]<base[[15,200]]).sum().tolist())
  row=dict(scale=sc,alg=alg)
  row.update({f'R{j}':r[j].median() for j in r})
  for i,j in [(5,15),(10,15),(15,50),(50,100),(100,200)]:
   row[f'q{i}_{j}']=((r[j]/r[i])**(1/(j-i))).median()
   row[f'up{i}_{j}']=int((r[j]>r[i]).sum())
  row.update(p90=r[200].quantile(.9),worst=r[200].max(),frame=r[200].idxmax())
  out.append(row)
  z=r.loc[:,1:]
  ax.plot(z.columns,z.median(),color=col,label=label,marker='o',ms=3.5,lw=2)
  ax.fill_between(z.columns,z.quantile(.1),z.quantile(.9),color=col,alpha=.11)
 ax.set(xscale='log',yscale='log',title=f'FB scale = {sc}')
 ax.set_xticks([1,3,5,10,15,30,50,100,200],labels=[1,3,5,10,15,30,50,100,200],fontsize=8)
 ax.grid(True,which='major',alpha=.23)
 ax.spines[['top','right']].set_visible(False)
 ax.set_xlabel('帧内迭代轮数',fontproperties=fp)
axs[0].set_ylabel('trial 力残差 (mN)',fontproperties=fp)
axs[0].legend(prop=fp,frameon=False)
fig.suptitle('同一组 30 帧各自迭代    实线为中位数，阴影为 P10–P90',fontproperties=fp,fontsize=14)
fig.tight_layout()
fig.savefig(p/'compare.png',dpi=170)
df=pd.DataFrame(out)
df.to_csv(p/'summary.csv',index=False)
print(df['scale alg R3 R15 R50 R100 R200 q5_15 q15_50 q100_200 up100_200 p90 worst frame'.split()].round(4).to_string(index=False))
