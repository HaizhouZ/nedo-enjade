from pathlib import Path
import numpy as np,pandas as pd,os,sys
os.chdir(Path(__file__).resolve().parent)
pref=sys.argv[1] if len(sys.argv)>1 else ''
arms=['fb','matched','soft'] if pref!='split_' else ['force','normalK','joint','rest','full']
out=[]
for law in arms:
 p=Path(pref+law+'_time.csv')
 if not p.exists():continue
 z=pd.read_csv(p)
 assert len(z)==30*12*20
 v=z.query('phase in [1,-1]').copy()
 index=['frame','period']
 r=v.query('iteration<=16').groupby(index)[['applied','rhs','dx','pre_rhs','k_before']].mean()
 for i in [1,2,5,16,17,20]:
  r['a'+str(i)]=v[v.iteration==i].groupby(index).applied.mean()
 r['tail']=v.query('8<iteration<=16').groupby(index).applied.mean()
 for key in ['applied','rhs','a1','a2','a5','a16','a17','a20','tail','k_before']:
  r[key+'_pct']=100*(r[key]/r[key].xs(0,level='period').reindex(r.index,level=0)-1)
 for phase,name in [(0,'base'),(2,'repeat')]:
  r[name]=z.query('phase==@phase and iteration<=16').groupby('frame').applied.mean().reindex(r.index,level=0)
 r['worse']=r.applied_pct>0
 r['noise']=100*(r.repeat/r.base-1)
 r['vsbase']=100*(r.applied/r.base-1)
 out.append(r.reset_index().assign(law=law))
x=pd.concat(out)
x.to_csv(pref+'paired.csv',index=False)
g=x.groupby(['law','period'])
s=g.median(numeric_only=True)
s['worse']=g.worse.sum()
s['p10']=g.applied_pct.quantile(.1);s['p90']=g.applied_pct.quantile(.9)
s.to_csv(pref+'summary.csv')
print(s[['base','applied','applied_pct','p10','p90','worse','rhs_pct','a1_pct','a17_pct','a20_pct','noise']].round(2).to_string())
