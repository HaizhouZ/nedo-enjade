from pathlib import Path
import pandas as pd, numpy as np
p=Path('eval/explain')
records=[]
for f in sorted(p.glob('*.csv')):
 if '__' not in f.name and not f.name.startswith('tangent'):continue
 d=pd.read_csv(f).query("j<=50");ok=d.dropna(subset=['R']);z=ok.pivot(index='frame',columns='j',values='R').reindex(index=range(615,1200,20),columns=[5,10,15,20,30,50])
 out=dict(physics_net=f.stem,complete=z[50].count())
 for j in (5,15,30,50):
  out[f'R{j}']=z[j].median()
 out['p90']=z[50].quantile(.90)
 out['drop_30_50_pct']=100*(1-((z[50]/z[30])**.05).median())
 for k in ['Kn','Kt','offset_n','offset_t','rhs','cos_R_rhs','active_fraction','obstacle_fraction','top1pct']:
  if k in d:out[k]=d[d.j==50][k].median()
 records.append(out)
 if f.stem in ['cubic_al__cubic_al','cubic_al_embedded__cubic_al_embedded']:
  print(f.stem)
  print(ok.groupby('j')[['R0','R','bulk','dN','dT','no_dT','no_dN','frozen','d2_bulk','d2_N','d2_T','cos_step','cos_rhs']].median().loc[lambda x:x.index.isin([5,15,50])].round(4).to_string())
  tail=ok[ok.j>=30]
  print(tail[['vertices','active_fraction','obstacle_fraction','top1pct','d2_bulk','d2_N','d2_T']].median().round(3).to_dict())
res=pd.DataFrame(records)
print(res.round(4).to_string(index=False))
res.to_csv(p/'overview.csv',index=False)
