import numpy as np,pandas as pd
from pathlib import Path
d=Path(__file__).resolve().parent
rows=[];y={}
for k in ('old','embed','cubic_al_embedded','cubic_al_embedded_high','official05_50','official08_50'):
 x=y[k]=pd.read_csv(d/(k+'.csv')).pivot(index='frame',columns='outer',values='rms_N' if k.startswith('official') else 'applied_rms_N')*1e3
 assert x.index.tolist()==list(range(605,1200,10)) and x.shape==(60,51) and np.isfinite(x.values).all()
 if not k.startswith('official'):np.testing.assert_allclose(x[0],y['old'][0],atol=1e-5)
 rows.append(dict(model=k,R5=x[5].median(),R15=x[15].median(),P90=x[15].quantile(.9),maxR15=x[15].max(),n100=(x[15]>100).sum(),R30=x[30].median(),R50=x[50].median(),remaining=100*(x[50]/x[15]).median()))
 if k.startswith('cubic'):
  ix=y['embed'][15]>100
  print(k,'max',x[15].nlargest(5).round(2).to_dict(),'vs embed',sum(x[15]<y['embed'][15]),'vs old',sum(x[15]<y['old'][15]),'8 FB outliers',x.loc[ix,15].round(2).to_dict(), 'R5 p90',x[5].quantile(.9))
a=pd.DataFrame(rows);print(a.round(3).to_string(index=False));a.to_csv(d/'compare_al.csv',index=False)
