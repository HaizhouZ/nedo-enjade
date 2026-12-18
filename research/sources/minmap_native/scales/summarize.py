import numpy as np,pandas as pd
from pathlib import Path
import os,sys
os.chdir(Path(__file__).resolve().parent)
tables=[]
for t in 'NM':
 x=pd.read_csv('detail_'+t+'.csv')
 def get(s):return x[[s+c for c in 'xyz']].values
 for s in 'NMC':
  x[s]=np.exp(np.log(get(s+'_gain')).mean(1))
 for s in ['scale','actual',t+'_dir']:
  x[s if s!=t+'_dir' else 'dir']=np.sqrt((get(s)**2).mean(1))
 x['preferUp']=(x.training_grad<0).astype(int)
 x['Mlarge']=(x.M>x.N).astype(int)
 x['MlargeZ']=(x.M_gainz>x.N_gainz).astype(int)
 y=x.groupby('j')
 z=y[['N','M','C','scale','actual','dir','R','N_gainz','M_gainz','scalez','actualz','Kload','Kmax','K90','Kall']].median().join(y[['preferUp','Mlarge','MlargeZ']].sum())
 print(t,z.loc[[1,2,3,4,5,10,15]].round(3).to_string())
 z['source']=t
 tables.append(z)
pd.concat(tables).to_csv('summary.csv')
for t in 'NM':
 x=pd.read_csv((sys.argv[1] if len(sys.argv)>1 else 'pulse_')+t+'.csv')
 x=x.pivot(index=['j','frame'],columns='factor',values='R').dropna()
 x.columns=['sm','base','rep','lg']
 b=(x.base+x.rep)/2
 x['up']=x.lg<b;x['down']=x.sm<b;x['tie']=abs(x.rep-x.base)/b
 x['chooseUp']=x.lg<x.sm
 x['du']=100*(x.lg/b-1);x['dd']=100*(x.sm/b-1)
 y=x.groupby(level=0)
 print(t,y.median()[['sm','base','lg','dd','du','tie']].join(y[['down','up','chooseUp']].sum()).join(y.tie.quantile(.9).rename('jitter90')).round(4).to_string())
