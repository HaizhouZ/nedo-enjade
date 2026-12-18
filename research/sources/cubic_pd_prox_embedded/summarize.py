from pathlib import Path
import pandas as pd,numpy as np,json
here=Path(__file__).resolve().parent
arms=['cubic_primal_dual','cubic_pd_fb_embedded','cubic_pd_prox_embedded','cubic_pd_direct_embedded']
out=here.parent/arms[0]
rows=[]
def append(name,mode,z,step):
 a=z.pivot(index='frame',columns='outer',values='rms_N').reindex(index=range(605,1201,10),columns=range(16))
 a=a.replace([np.inf,-np.inf],np.nan).dropna()
 b=dict(arm=name,mode=mode,step=step,valid=len(a))
 for j in [0,1,5,15]:
  b[f'r{j}_mN']=a[j].median()*1000
 b['p90_mN']=a[15].quantile(.9)*1000
 for i,j in [(0,15),(1,5),(1,15),(5,15)]:b[f'remain_{i}_{j}_pct']=100*(a[j]/a[i]).median()
 b['worse15']=int((a[15]>a[5]).sum())
 if 'applied_rms_N' in z:b['applied15_mN']=1000*z[(z.outer==15)&z.frame.isin(a.index)].applied_rms_N.median()
 rows.append(b)
append('old_FB500','cold',pd.read_csv(here.parent/'legacy_fb_review/pcg/native_fb500.csv'),500000)
for name in ['old_FB500',*arms]:
 src=out if name=='old_FB500' else here.parent/name
 if name!='old_FB500':
  for p in sorted((src/'eval').glob('report_*.json')):
   step=json.loads(p.read_text())['step']
   append(name,'cold',pd.read_csv(src/'eval'/f'cold_{step:06d}.csv'),step)
 for t in (['old'] if name=='old_FB500' else ['500000']):
  p=src/'eval'/f'warm_{t}.json'
  if p.exists():
   w=json.loads(p.read_text())
   z=pd.read_csv(src/'eval'/f'warm_{t}.csv')
   append(name,'warm',z,500000)
   rows[-1].update(last=w['last'],angle=w['angle_deg'])
table=pd.DataFrame(rows)
table.to_csv(out/'ablation.csv',index=False)
print(table.groupby(['arm','mode']).tail(1).round(4).to_string(index=False))
