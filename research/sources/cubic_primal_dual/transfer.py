import pandas as pd,numpy as np
from pathlib import Path
base=Path(__file__).resolve().parent
rows=[]
for mode in ['old_FB500','cubic_pd_fb_embedded','cubic_primal_dual','cubic_pd_prox_embedded','cubic_pd_direct_embedded']:
 p=(base.parent/mode/'eval/cold_transfer.csv') if mode!='old_FB500' else base.parent/'legacy_fb_review/pcg/native_fb500.csv'
 if not p.exists(): continue
 df=pd.read_csv(p)
 if df.frame.nunique()!=60:continue
 x=df.pivot(index='frame',columns='outer',values='rms_N').reindex(columns=range(16)).dropna()
 dual=df.pivot(index='frame',columns='outer',values='applied_rms_N').reindex(columns=range(16)).dropna()
 assert x.index.equals(dual.index)
 rows.append(dict(mode=mode,valid=len(x),r0_mN=1000*x[0].median(),r1_mN=1000*x[1].median(),r5_mN=1000*x[5].median(),r15_mN=1000*x[15].median(),p90_mN=1000*x[15].quantile(.9),remain_1_15_pct=100*(x[15]/x[1]).median(),remain_5_15_pct=100*(x[15]/x[5]).median(),applied15_mN=1000*dual[15].median(),RMS_check=df.rms_check_N.max()))
z=pd.DataFrame(rows)
z.to_csv(base/'transfer.csv',index=False)
print(z.round(4).to_string(index=False))
