import numpy as np,pandas as pd
from pathlib import Path
d=Path(__file__).resolve().parent
rows=[]
ix=[745,805,825,845,855,1075,1095,1195]
for f in sorted(d.glob('grid_??[0-9]*.csv')):
 x=pd.read_csv(f)
 r=x[x.j==15].set_index('frame')
 y=x[x.frame.isin(ix)]
 z=y[y.j==5]
 if len(r)!=60:continue
 rows.append(dict(law=f.stem[5],net=f.stem[6],factor=float(f.stem[7:])/100,R3=x[x.j==3].R.median(),R15=r.R.median(),P90=r.R.quantile(.9),maxR=r.R.max(),over100=(r.R>100).sum(),Lmax=y.groupby('frame').L.max().median(),L15=r.loc[ix].L.median(),R15_8=r.loc[ix].R.median(),p5=z.pmax.median()))
t=pd.DataFrame(rows).sort_values(['law','net','factor'])
print(t.round(2).to_string(index=False));t.to_csv(d/'scale_grid.csv',index=False)
