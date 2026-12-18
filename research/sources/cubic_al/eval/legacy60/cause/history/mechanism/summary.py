import numpy as np,pandas as pd,sys
bad=[745,805,825,845,855,1075,1095,1195]
def load(tag):
 return pd.read_csv('causal_'+tag+'.csv',dtype=dict(arm=str))
def comp(x):
 y=x[x.j==15];sub=y[y.frame.isin(bad)]
 t=y.groupby('arm').R.agg(['size','median',lambda a:a.quantile(.9),lambda a:(a>100).sum()])
 t.columns=['n','median','P90','>100']
 t['tail_med']=sub.groupby('arm').R.median()
 t['tail_mean']=sub.groupby('arm').R.mean()
 t['tail_load']=sub.groupby('arm').Lmax.median()
 t['rhs90']=y.groupby('arm').rhs.quantile(.9)
 t['rhs_med']=y.groupby('arm').rhs.median()
 t['tail_rhs']=sub.groupby('arm').rhs.median()
 print(t.round(2).to_string())
 return t
if __name__=='__main__':
 for tag in sys.argv[1:]:
  x=load(tag); print(tag);t=comp(x); t.to_csv('table_'+tag+'.csv')
