from pathlib import Path
import numpy as np,pandas as pd
r=[];s=[]
for name in ['FBpcg','Mpcg','FB','M','M50','F','C','CH','CE','CEH','M50pcg','FBhard','FBhardpcg','Mhard','Mhardpcg']:
 if not Path(name+'.csv').exists():continue
 df=pd.read_csv(name+'.csv')
 assert len(df)==720 and df.bias_err.max()<.1 and df.target_err.max()<.1
 for j,x in df.groupby('j'):
  r.append([name,j,(x.hard>0).sum(),100*x.hardloadN.sum()/max(x.loadN.sum(),1.e-8),*x.depth.quantile([.5,.9,1]),*x.over.quantile([.5,.9,1]),sum(x.over>1),sum(x.over>10),sum(x.thickness_over>1),x.law.median(),x.R_mN.median()])
 path=Path(name+'_geometry.csv')
 if not path.exists():continue
 y=pd.read_csv(path).merge(df,on=['frame','j'])
 for j,x in y.groupby('j'):
  s.append([name,j,len(x),*x.max_over.quantile([.5,.9,1]),sum(x.max_over>1),sum(x.max_over>10),sum(x.physical>1),x.physical.max(),x[['cross_layers','cross_self','cross_ball']].sum().sum(),x.loc[x.max_over.idxmax()].frame,x.over_ball.max(),x.over_layers.max(),x.over_self.max(),abs(x['over']-x.max_over).max()])
a=pd.DataFrame(r,columns='method j at_hard hard_load_pct depth_med depth90 depthmax med p90 max over1 over10 physical1 law_med R'.split())
b=pd.DataFrame(s,columns='method j n med p90 max over1 over10 physical1 physical_max crossings worst_frame ball layers self max_delta'.split())
a.to_csv('row_summary.csv',index=False);b.to_csv('geometry_summary.csv',index=False)
print(a.query('j in [15,50]').round(2).to_string(index=False));print(b.query('j in [15,50]').round(2).to_string(index=False))
