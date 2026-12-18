import pandas as pd,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
fm.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':10,'axes.unicode_minus':False})
jobs=['FBpcg','FB','Mpcg','M']
names=['FB · PCG','FB · NeDO','MinMap · PCG','MinMap · NeDO']
tables=[]
for flag in ('strong','wide','light'):
 for job in jobs:
  d=pd.read_csv(flag+'_'+job+'_check.csv')
  assert d.topN.notna().all() and d.target_error.max()<.001
  d['regime']=flag
  d['solver']=job
  d['min_gap_um']=d[['self_gap','layers_gap','plate_signed']].min(axis=1)
  d['limit_um']=0 if flag=='wide' else 400
  d['limit_error_um']=(d.limit_um-d.min_gap_um).clip(lower=0)
  d['overlap']=d.physical_um>0
  d['intersect']=d.filter(regex='^cross').sum(axis=1)>0
  d.rename(columns={'violation':'shortfall_to_400um','over':'row_limit_error_um'},inplace=True)
  tables.append(d)
df=pd.concat(tables,ignore_index=True)
df.to_csv('trials.csv',index=False)
z=df.groupby(['regime','solver','j']).agg(n=('i','count'),min_gap_med=('min_gap_um','median'),err_med=('limit_error_um','median'),err_p90=('limit_error_um',lambda a:a.quantile(.9)),overlap=('overlap','sum'),intersections=('intersect','sum'),load_med=('topN','median'),median_residual_mN=('R_mN','median'),median_hard_pct=('hard_pct','median'))
z.to_csv('summary.csv')
print(z.loc[(slice(None),slice(None),50),:].round(2).to_string())
u=df[df.j==50].pivot(index=['solver','i','extra','slack','phase'],columns='regime',values='min_gap_um')
print((u.strong-u.wide).groupby(level=0).agg(['median',lambda a:(a>0).sum()]))
fig,panels=plt.subplots(1,3,figsize=(12,4.3))
for k,(j,name) in enumerate(zip(jobs,names)):
 c=['#007767','#c43f12','#229a9e','#e59811'][k]
 x=z.loc['strong',j]
 for ax,f in zip(panels[:2],['err_med','median_residual_mN']):
  ax.plot(x.index,x[f],color=c,marker='os'[k//2],linestyle=['-','--'][k//2],lw=2,ms=5,label=name)
  ax.set_xticks(x.index);ax.set_xlabel('外迭代轮数');ax.set_yscale('log')
 ax=panels[2]
 ax.plot([0,1],[z.loc[reg,j,50]['min_gap_med'] for reg in ('wide','strong')],color=c,marker='os'[k//2],linestyle=['-','--'][k//2],lw=2,ms=6)
for ax,title in zip(panels,['最大硬边界越界量 (μm)','自由顶点力平衡 RMS (mN)','第 50 轮最小净间隙 (μm)']):
 ax.set_title(title,fontsize=12,pad=12);ax.grid(axis='y',alpha=.2);ax.spines[['right','top']].set_visible(False)
for ax,ticks in zip(panels,[ [3,10,30,100,300,1000],[3,10,30,100,300,1000,3000,10000] ]):
 ax.set_yticks(ticks,[str(i) for i in ticks])
ax=panels[2];ax.axhline(400,color='#475569',lw=1,ls=':');ax.set_xticks([0,1],['0 μm','400 μm']);ax.set_xlim(-.17,1.18);ax.set_xlabel('硬边界位置（保持夹板运动相同）')
fig.suptitle('四层布强挤压   /   60 组单步冷启动试验的中位数',fontsize=15,y=.98)
fig.legend(*panels[0].get_legend_handles_labels(),loc='lower center',frameon=False,ncol=4)
fig.subplots_adjust(left=.065,right=.98,bottom=.24,top=.78,wspace=.33)
fig.savefig('press.png',dpi=165)
