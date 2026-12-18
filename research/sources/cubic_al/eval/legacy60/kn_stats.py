from pathlib import Path
import pandas as pd, numpy as np
d=Path(__file__).resolve().parent
def tab():
 data=[]
 for f in sorted(d.glob('kn_*.csv')):
  if f.stem in ('kn_stats','kn_pairs'):continue
  x=pd.read_csv(f)
  for (level,j),t in x.groupby(['level','j']):
   m=t.median()
   data.append([f.stem[3:],level,j,len(t),m.K,m['median'],m.p90,m.allK,m.maxK,m.active,m.R,t.R.quantile(.9)])
 return pd.DataFrame(data,columns='run param j n K Kmed K90 Kall Kmax active R R90'.split())
if __name__=='__main__':
 a=tab()
 print(a.round(2).to_string(index=False))
 a.to_csv(d/'kn_stats.csv',index=False)
