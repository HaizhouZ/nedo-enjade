from pathlib import Path
import numpy as np, json,pandas as pd
from matplotlib import pyplot as plt, font_manager
base=Path(__file__).parent
def collect(folder):
 rows=[]
 for s in (318,321,322,323):
  for i in range(27):
   a=json.loads((base/f'{folder}{s}/{i:02}.json').read_text())
   orig=json.loads((base/f's{s}/{i:02}.json').read_text())
   assert all(a[k]==orig[k] for k in ['frame','path','src','physics'])
   for x in a['rows']:
    rows.append(dict(scene=a['src'],key=100*s+i,**x))
 d=pd.DataFrame(rows)
 d.to_csv(base/f'{folder}_rows.csv',index=False)
 return d
def tab(d,j,field='post'):
 t=d[d.step==j].pivot(index='key',columns='alg',values=field).fillna(np.inf)
 t['scene']=d.groupby('key').scene.first()
 return t
def report(t):
 u=t.drop(columns='scene')
 print(pd.DataFrame(dict(median=u.median(),p90=u.quantile(.90,interpolation='nearest'),winsN=u.gt(t.base,axis=0).sum(),fail=(u==np.inf).sum(),ratio=u.div(t.base,axis=0).median(),geo=np.exp(np.log(u.div(t.base,axis=0)).mean()))).round(4))
p=collect('p')
l=collect('l')
assert len(l.key.unique())==108
print('projection')
report(tab(p,15))
for j in [1,5,15,30,50]:
 print(j)
 report(tab(l,j))
 if j in [15,50]:
  print('alternative presolve RHS')
  report(tab(l,j,'rhs_post'))
  t=tab(l,j)
  print(t.assign(win=t.base<t.B80_0,ratio=t.B80_0/t.base).groupby('scene').agg({'win':'sum','base':'median','B80_0':'median','ratio':'median'}).round(3))
print('repeats')
a=tab(l,15);b=tab(p,15);f=pd.read_csv(base/'fit.csv');t=f[f.step==15].set_index('key')
for v in [b.base,t.post]:
 print(np.maximum(a.base/v,v/a.base).quantile([.5,.9,1]))
print('fits')
print(f.groupby('scene')[['Jacobi','Block','Block+momentum','Block+momentum+graph','blocal','wrong']].mean().round(3).to_string())
# Compare motion-level performance on identical panel, show individual paired observations.
font_manager.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.spines.top':False,'axes.spines.right':False,'font.size':11})
fig,(ax,bx)=plt.subplots(1,2,figsize=(12,5.4),width_ratios=[1,1.35],layout='constrained')
m=f.groupby('step').mean(numeric_only=True)
for col,label,color in [('Block','Block Jacobi','#255699'),('Block+momentum','加上轮位移','#c1571a'),('Block+momentum+graph','再加一跳邻居','#168270'),('blocal','逐顶点独立调步长','#775599')]:
 ax.plot(m.index,m[col]*100,label=label,lw=2,color=color)
ax.legend(frameon=False,loc='lower left',fontsize=10)
ax.set_ylim(0,100);ax.set_xlim(1,15);ax.set_xticks([1,5,10,15]);ax.grid(axis='y',alpha=.18);ax.set_title('同状态拟合  ·  可解释的位移平方占比 (%)',pad=13)
ax.set_xlabel('帧内迭代轮数')
names=['人体 VTO','双层布','三层布','四层布','移动障碍物','移动支撑面 2 层','移动支撑面 3 层','移动支撑面 4 层','障碍物']
bx.axvline(0,color='#737984',lw=1)
for j,offset,color in [(15,-.16,'#255699'),(50,.16,'#c1571a')]:
 t=tab(l,j)
 assert np.isfinite(t[['base','B80_0']]).all().all()
 for k,(_,sub) in enumerate(t.groupby('scene')):
  x=np.log10(sub.B80_0/sub.base)
  bx.scatter(x,np.full(len(sub),k+offset),s=16,color=color,alpha=.38,lw=0)
  bx.scatter([np.median(x)],[k+offset],s=45,marker='D',color=color,label=f'第 {j} 轮' if not k else None)
bx.set_yticks(np.arange(9),names);bx.invert_yaxis();bx.legend(frameon=False,ncol=2,loc='upper center',bbox_to_anchor=(.5,-.12))
bx.set_title('独立推进  ·  Block Jacobi 残差 / NeDO 残差',pad=13)
bx.set_xlabel('← Block Jacobi 更低                  NeDO 更低 →')
lim=int(np.ceil(np.abs(bx.get_xlim()).max()));bx.set_xticks(range(-lim,lim+1),[f'$10^{{{i}}}$' for i in range(-lim,lim+1)])
bx.grid(axis='y',alpha=.15)
fig.savefig(base/'jacobi.png',dpi=155)
