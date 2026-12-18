import pandas as pd,numpy as np
from pathlib import Path
base=Path(__file__).resolve().parent
data=[]
for m in ['old','cubic_pd_fb_embedded','cubic_primal_dual','cubic_pd_prox_embedded','cubic_pd_direct_embedded']:
 d=base if m=='old' else base.parent/m
 tag='old' if m=='old' else 'transfer'
 for key in [tag,'500000']:
  p=d/f'eval/loads_{key}.csv'
  if not p.exists() or (m=='old' and key=='500000'):continue
  x=pd.read_csv(p)
  if x.frame.nunique()!=60:continue
  for j in [1,5,15]:
   y=x[x.outer==j].dropna()
   data.append(dict(name=m,weight='old' if key==tag else 'retrained',outer=j,valid=len(y),rms_mN=y.rms_N.median()*1e3,applied_mN=y.applied_rms_N.median()*1e3,load_N=y.load_N.median(),presolve_N=y.prediction_N.median(),worst_depth_mm=y.depth_m.median()*1e3,slip=(y.load_slip_W/y.load_N.replace(0,np.nan)).median()))
s=pd.DataFrame(data)
if len(s):
 print(s[s.outer.eq(15)].round(4).to_string(index=False))
 s.to_csv(base/'loads_summary.csv',index=False)
