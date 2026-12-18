"""Join raw files only after checkpoint validation. Never replace an invalid frame by a retry."""
from pathlib import Path
import json, numpy as np, pandas as pd, os
root=Path(__file__).resolve().parent
os.chdir(root)
names=['old_FB500','cubic_pd_fb_embedded','cubic_primal_dual','cubic_pd_prox_embedded','cubic_pd_direct_embedded']
labels=['FB + 原生摩擦','FB + 内嵌摩擦','近端三次 + 原生摩擦','近端三次 + 内嵌摩擦','直接三次 + 内嵌摩擦']
colors=['#687184','#994d94','#257f94','#166641','#cd601b']
def measure(x):
 x=x.pivot(index='frame',columns='outer',values='rms_N').reindex(index=range(605,1201,10),columns=range(16))
 x=x.replace([np.inf,-np.inf],np.nan).dropna()*1e3
 return dict(count=len(x),r1=x[1].median(),r5=x[5].median(),r15=x[15].median(),p90=x[15].quantile(.9),
             remain_5=100*(x[15]/x[5]).median(),remain_1=100*(x[15]/x[1]).median()),x
def load():
 cold={};applied={};results=[];warm=[];curves={};angles={}
 for name,label in zip(names,labels):
  old=name==names[0]
  d=root if old else root.parent/name
  tag='old' if old else '500000'
  if not (d/f'eval/warm_{tag}.json').exists():continue
  path=root.parent/'legacy_fb_review/pcg/native_fb500.csv' if old else d/'eval/cold_500000.csv'
  df=pd.read_csv(path)
  vals,cold[name]=measure(df)
  rec=dict(name=name,label=label,**vals)
  applied[name]=df.loc[df.outer==15].set_index('frame')['applied_rms_N'].loc[cold[name].index]*1000
  rec['applied15']=applied[name].median()
  rec['applied90']=applied[name].quantile(.9)
  rec['lower_than_init']=int((cold[name][15]<cold[name][0]).sum())
  p=d/f'eval/loads_{tag}.csv'
  if p.exists():
   v=pd.read_csv(p).query('outer==15')
   rec['load_N']=v.load_N.median()
   rec['slip_m_s']=(v.load_slip_W/v.load_N.replace(0,np.nan)).median()
   rec['depth_mm']=v.depth_m.median()*1000
  rr=[];traces=[];rot=[]
  for rep in range(1,4):
   path=d/'eval'/('' if rep==1 else f'repeat{rep}')
   if not (path/f'warm_{tag}.json').exists():continue
   w=json.loads((path/f'warm_{tag}.json').read_text())
   data=pd.read_csv(path/f'warm_{tag}.csv')
   stats,trace=measure(data)
   ws=dict(name=name,repeat=rep,frame=w['last'],angle=w['angle_deg'],**stats)
   warm.append(ws)
   if w['last']==1200:
    assert stats['count']==60
    rr.append(ws);traces.append(trace.median().to_numpy())
    rot.append(np.load(path/f'angle_{tag}.npy').mean(1))
  rec['runs']=len(rr)
  if rr:
   summary=pd.DataFrame(rr)
   for key in ['r15','remain_5','remain_1','angle']:
    rec['warm_'+key]=summary[key].median()
   rec['min_angle']=summary.angle.min();rec['max_angle']=summary.angle.max()
   curves[name]=np.median(traces,0);angles[name]=np.median(rot,0)
  if not old:
   z=json.loads((d/'train/train.jsonl').read_text().splitlines()[-1])
   rec['updates_s']=500000/z['seconds']
   rec['run_url']=(d/'run_url').read_text().strip()
  results.append(rec)
 out=pd.DataFrame(results);out.to_csv('results.csv',index=False);pd.DataFrame(warm).to_csv('repeat_metrics.csv',index=False)
 print(out.drop(columns=['run_url','label'],errors='ignore').round(3).to_string(index=False))
 pairs=[]
 for i,j in [(0,1),(0,2),(2,3),(1,3),(3,4)]:
  if names[j] not in cold:continue
  a,b=cold[names[i]],cold[names[j]]
  common=a.index.intersection(b.index)
  x,y=a.loc[common],b.loc[common]
  u,v=applied[names[i]].loc[common],applied[names[j]].loc[common]
  pairs.append(dict(before=names[i],after=names[j],paired=len(x),applied_lower=int((v<u).sum()),applied_ratio=(v/u).median(),lower=int((y[15]<x[15]).sum()),median_paired_ratio=(y[15]/x[15]).median(),p90_ratio=(y[15]/x[15]).quantile(.9),faster=int(((y[15]/y[5])<(x[15]/x[5])).sum())))
 pd.DataFrame(pairs).to_csv('matched.csv',index=False)
 return cold,curves,angles
def plot(cold,curves,angles):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from matplotlib.font_manager import FontProperties
 font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',size=10)
 fig,axes=plt.subplots(1,3,figsize=(12.5,4.8))
 fig.subplots_adjust(top=.77,bottom=.24,left=.065,right=.983,wspace=.26)
 for key,label,color in zip(names,labels,colors):
  if key not in cold:continue
  axes[0].plot(range(16),cold[key].median(),label=label,color=color,lw=2.2)
  if key in curves:axes[1].plot(range(16),curves[key],color=color,lw=2.2)
  if key in angles:axes[2].plot(np.arange(601)/300,angles[key],color=color,lw=2.2)
 axes[2].set_xticks([0,.5,1,1.5,2])
 axes[2].set_xlabel('旋转开始后的时间（秒）',fontproperties=font)
 for i,ax in enumerate(axes):
  ax.spines[['top','right']].set_visible(False)
  ax.set_title(['固定 60 帧，冷启动','连续仿真，保留历史','五层平均跟转角（度）'][i],fontproperties=font,fontsize=13,pad=13)
  ax.grid(axis='y',alpha=.22)
  if i<2:
   ax.set_yscale('log');ax.set_xlabel('帧内迭代轮次',fontproperties=font)
   ax.set_xticks([0,1,5,10,15]);ax.set_xlim(-.2,15.2);ax.set_ylim(.55,350)
   ax.set_ylabel('力残差中位数（mN）',fontproperties=font)
 fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=5,prop=font,frameon=False)
 fig.text(.065,.94,'NeDO   /   旋转球接触消融     •     50 万步权重     •     300 Hz',fontproperties=font,fontsize=14)
 fig.savefig('curves.png',dpi=160)
if __name__=='__main__':plot(*load())
