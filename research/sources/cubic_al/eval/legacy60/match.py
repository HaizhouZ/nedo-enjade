from pathlib import Path
import pandas as pd,numpy as np
d=Path(__file__).resolve().parent
def get(k):
 x=pd.read_csv(d/f'kn_{k}.csv')
 return x.set_index(['frame','j']).sort_index()
h,b,s=get('high'),get('fb'),get('sweep')
def split(a,rem):
 return a.loc[a.index.get_level_values('frame')%20==rem]
def target(a):return split(a,5).xs(15,level='j').K.median()
c=split(s,5).xs(15,level='j').groupby('level').K.agg(['median','count'])
assert (c['count']==30).all()
u=abs(np.log(c['median']/target(h))).idxmin()
print(c,'target',target(h),'selected',u)
m=s[s.level==u]
def compare(left,right):
 assert left.index.equals(right.index)
 out=[]
 for j in [0,1,3,5,10,15]:
  i,k=left.xs(j,level='j'),right.xs(j,level='j')
  t=i.K/k.K
  out.append(dict(j=j,Kcub=i.K.median(),Kfb=k.K.median(),Kratio=t.median(),p10=t.quantile(.1),p90=t.quantile(.9),within10=((t-1).abs()<=.1).sum(),R_C=i.R.median(),R_F=k.R.median(),P90_C=i.R.quantile(.9),P90_F=k.R.quantile(.9),maxC=i.R.max(),maxF=k.R.max(),Cwins=sum(i.R<k.R)))
 return pd.DataFrame(out)
for rem in [15,None]:
 z=compare(split(h[h.index.get_level_values('j')<=15],rem),split(m,rem)) if rem else compare(h[h.index.get_level_values('j')<=15],m)
 print(z.round(3).to_string(index=False))
 z.to_csv(d/('matched_holdout.csv' if rem else 'matched_all.csv'),index=False)
