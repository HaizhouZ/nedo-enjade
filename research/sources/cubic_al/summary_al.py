from pathlib import Path
import json,pandas as pd,numpy as np
here=Path(__file__).resolve().parent
arms=['cubic_al','cubic_al_embedded','cubic_al_control_fb','cubic_al_high','cubic_al_embedded_high']
stat=[];checks=[];long=[]
def metrics(name,z):
 a=z.pivot(index='frame',columns='outer',values='applied_rms_N').reindex(index=range(615,1200,20),columns=range(51))*1000
 row={'arm':name,'complete50':len(a.dropna())}
 for j in [0,5,15,30,50]:
  row[f'R{j}_mN']=a[j].median()
  row[f'n{j}']=a[j].count()
 for i,j in [(5,15),(15,30),(30,50)]:
  row[f'drop_pct_{i}_{j}']=100*(1-((a[j]/a[i])**(1/(j-i))).median())
 long.append(row)
old=here.parent/'cubic_primal_dual/stiffness/ratio/rate/fb.csv'
metrics('old_FB500',pd.read_csv(old).rename(columns=dict(rms_N='applied_rms_N')))
for name in arms:
 d=here.parent/name
 log=d/'train/train.jsonl'
 if not log.exists():continue
 a=[json.loads(l) for l in log.open() if l.endswith('\n')]
 if not a:continue
 r=a[-1]
 step=r['step'];seconds=r['seconds']
 stat.append(dict(arm=name,step=step,steps_per_s=round(step/seconds,1),accepted_last_1k=round(np.mean([v['accepted_fraction'] for v in a[-10:]]),4),remaining_min=round((500000-step)*seconds/step/60,1),wandb=(d/'run_url').read_text() if (d/'run_url').exists() else ''))
 ev=d/'eval'
 for file in sorted(ev.glob('report_*.json')):
  v=json.loads(file.read_text())
  h=ev/f"cold_{v['step']:06d}.csv"
  z=pd.read_csv(h)
  mat=z.pivot(index='frame',columns='outer',values='applied_rms_N').reindex(index=range(605,1200,10),columns=range(16)).dropna()*1000
  checks.append(dict(arm=name,step=v['step'],valid=len(mat),R5_mN=mat[5].median(),R15_mN=mat[15].median(),P90_mN=mat[15].quantile(.9),drop_5_15_pct=100*(1-((mat[15]/mat[5])**.1).median()),rhs15_mN=v.get('rms_N_15',np.nan)*1000))
 path=ev/'extended_500000.csv'
 if (ev/'extended.done').exists():metrics(name,pd.read_csv(path))
for name,data in [('progress',stat),('checks',checks),('rates',long)]:
 if data:
  table=pd.DataFrame(data)
  tmp=here/(name+'.tmp')
  table.to_csv(tmp,index=False)
  tmp.replace(here/(name+'.csv'))
