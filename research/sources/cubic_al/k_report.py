import pandas as pd,numpy as np
from pathlib import Path
base=Path(__file__).resolve().parent
out=[]
def record(name,step,d):
 t=d.pivot(index='frame',columns='j',values='k').reindex(index=list(range(615,1200,20)),columns=[5,10,15])
 t=t.replace([np.inf,-np.inf],np.nan).dropna()
 med=t.median()
 out.append({'arm':name,'checkpoint':step,'complete15':len(t),'K5':med[5],'K10':med[10],'K15':med[15],'K_geomean':med.prod(skipna=False)**(1/3)})
for name in ('cubic','fb'):
 d=pd.read_csv(base.parent/f'cubic_primal_dual/stiffness/ratio/sweep/{name}_1_0.csv').rename(columns={'K_rms':'k'})
 record(name,'500000',d)
for job in ('cubic_al','cubic_al_embedded','cubic_al_high','cubic_al_embedded_high'):
 for f in sorted((base.parent/job/'eval').glob('holdout_*.csv')):
  record(job,f.stem.split('_')[-1],pd.read_csv(f))
pd.DataFrame(out).to_csv(base/'K_summary.csv',index=False)
