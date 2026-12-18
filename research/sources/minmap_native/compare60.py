from pathlib import Path
import pandas as pd,numpy as np
data=Path('../cubic_al/eval/legacy60')
rows=[]
sources=[('FB native',data/'old.csv'),('FB embedded',data/'embed.csv'),('cubic embedded',data/'cubic_al_embedded.csv')]
sources.append(('PCG 15x20', Path('eval/pcg_inner20.csv')))
sources += [(f.stem, f) for f in sorted(Path('eval').glob('cold_*.csv'))]
for name,file in sources:
 t=pd.read_csv(file)
 x=t.pivot(index='frame',columns='outer',values='applied_rms_N')*1e3
 assert x.index.tolist()==list(range(605,1200,10))
 if name=='FB native':ref=x[0].to_numpy()
 init_error=np.max(np.abs(x[0].to_numpy()-ref))
 y=x[15]
 r=dict(model=name,n=y.count(),init_diff_mN=init_error,R5=x[5].median(),R15=y.median(),P90=y.quantile(.90),R15max=y.max(),above100=(y>100).sum(),R50=x[50].median() if 50 in x else np.nan)
 rows.append(r)
result=pd.DataFrame(rows)
print(result.round(3).to_string(index=False));result.to_csv('eval/compare60.csv',index=False)
