import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt,csv
from matplotlib.ticker import PercentFormatter
mpl.rcParams['font.family']='Noto Sans CJK JP'
rows=[r for r in csv.DictReader(open('recovery_trace/split.csv')) if r['frame']=='905']
fig,ax=plt.subplots(1,2,figsize=(11,4.3))
for m,c,label in [('pcg','#08786d','PCG（8 次内迭代）'),('native','#254fbc','NeDO 原训练目标'),('literal','#c25320','NeDO 端点力重训')]:
 r=[a for a in rows if a['method']==m]
 for a,key in zip(ax,['actual','churn']):
  a.plot(range(1,16),[float(z[key]) for z in r],color=c,lw=2.2,marker='o',ms=4,label=label)
for a,title in zip(ax,['切向力利用率（按摩擦上限功率加权）','局部法向载荷变动（绝对变化之和 / 前后总和）']):
 a.set_title(title,loc='left',fontsize=11,pad=12);a.yaxis.set_major_formatter(PercentFormatter(1));a.set_xlim(.8,15.2);a.set_ylim(-.02,1.03);a.set_xticks([1,3,5,7,9,11,13,15]);a.set_xlabel('帧内迭代轮次');a.grid(axis='y',color='#dfe5ed');a.spines[['top','right','left']].set_visible(False)
fig.subplots_adjust(top=.76,bottom=.17,wspace=.22,left=.07,right=.98)
fig.legend(*ax[0].get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False)
fig.savefig('recovery_trace/frame905.png',dpi=155)
