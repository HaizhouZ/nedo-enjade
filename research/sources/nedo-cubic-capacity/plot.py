import numpy as np
import json,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from pathlib import Path
from progress import jobs
from matplotlib.lines import Line2D
plt.rcParams.update({'font.sans-serif':['Noto Sans CJK JP','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'xtick.color':'#425668','ytick.color':'#425668','axes.labelcolor':'#425668','text.color':'#193047','font.size':10,'xtick.major.size':0,'ytick.major.size':0})
folder=Path('eval')
cols=['#6e87aa','#1e344a','#187fba','#069079','#8658b5','#d75e25']
labels=['64×1','96×1','128×1','96×2','128×2','96×1  硬接触']
def read(f):return json.loads(f.read_text())
fig,axes=plt.subplots(1,2,figsize=(12.6,5.6),gridspec_kw={'wspace':.20})
fig.subplots_adjust(left=.073,right=.98,top=.73,bottom=.22)
fig.text(.044,.92,'NeDO   /   50 万步后，增大网络会影响收敛和跟转吗？',fontsize=16,weight='bold')
fig.legend([Line2D([0],[0],color=c,linewidth=2.7,linestyle='--' if j==5 else '-') for j,c in enumerate(cols)],labels,ncol=6,frameon=False,loc='upper left',bbox_to_anchor=(.037,.89))
for ax,title in zip(axes,['同帧力残差   ·   六个起点的中位数','连续跟转角   ·   从第 0 帧开始仿真']):
 ax.set_title(title,loc='left',pad=10,fontsize=11,fontweight='bold')
 ax.set_axisbelow(True)
 ax.grid(axis='y',color='#dce4ec',lw=.7)
a,b=axes
a.set_yscale('log');a.set_xlim(0,200);a.set_xticks([0,15,50,100,150,200]);a.set_xlabel('帧内迭代轮数');a.set_ylabel('自由坐标力残差 RMS（mN）')
a.yaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:g}'))
a.axvspan(151,200,color='#f0f4f7',zorder=-1)
b.set_xlabel('仿真帧');b.set_xlim(600,1800);b.set_xticks([600,900,1200,1500,1800]);b.set_yticks([0,90,180,270,360]);b.yaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:g}°'))
b.axvline(1200,color='#a8b5be',lw=1,ls=':')
b.text(1220,355,'停转',fontsize=9,color='#617388')
for i,(j,col) in enumerate(zip(jobs,cols)):
 opts=dict(color=col,lw=1.65,ls='--' if i==5 else '-',alpha=.94)
 tag=f'{j}_500000'
 c=folder/(tag+'.json')
 if c.exists():
  from replicate_stats import read as load_trials
  v=np.median(load_trials(j),axis=0)
  a.plot(np.median(v,0),**opts)
 spin=folder/(tag+'_spin0_1800.npz')
 if i==5:
  for path in folder.glob('hard_w96d1_500000_spin0_1800_r*.npz'):
   with np.load(path) as d:b.plot(d['frame'],d['angle_deg'].mean(1),color=col,lw=1.2,alpha=.65,ls='--')
 if spin.exists():
  with np.load(spin) as d:
   x=d['frame'];y=d['angle_deg'].mean(1)
  b.plot(x,y,**opts)
  if x[-1]<1800:b.scatter(x[-1],y[-1],marker='x',s=38,color=col)
fig.text(.043,.078,'左图阴影对应第 151–200 轮。右图取五层布的平均角度，旋转自第 600 帧开始，第 1200 帧停止。',fontsize=9,color='#455b6e')
fig.text(.043,.033,'橙色虚线是硬接触初版。右图仅绘制转动阶段，硬接触 5 次中 2 次落布失败。不同接触律按各自方程计算残差。',fontsize=9,color='#455b6e')
fig.savefig('comparison.png',dpi=160,facecolor='white')
