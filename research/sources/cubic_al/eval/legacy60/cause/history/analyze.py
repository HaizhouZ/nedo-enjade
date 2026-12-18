import pandas as pd,numpy as np
from pathlib import Path
d=Path(__file__).resolve().parent
def load(name):
 return pd.concat([pd.read_csv(f) for f in d.glob(name+'_?.csv') if f.stat().st_size>500],ignore_index=True)
def calc(x):
 x=x.copy()
 x['up']=(x.raw_z<0)*100
 x['mag']=x.raw_z.abs()*1000
 x['raw']=x.raw_z*1000
 x['gmean']=np.cbrt(x.um_x*x.um_y*x.um_z)
 x['allup']=(x.raw_x+x.raw_y+x.raw_z<0)*100
 return x
a=load('train_replay')
print('counts',a.groupby(['law','model','j']).size().unstack())
print('count/err',a.valid.value_counts().to_dict(),a.finite.value_counts().to_dict(),a.loc[(a.valid==1)&(a.j.isin([2,3,4])), 'err'].quantile([.5,.99,1]).values)
x=calc(a[(a.valid==1)&(a.finite==1)])
x['id']=x.source+'-'+x.batch.astype(str)+'-'+x.key
print('unique',x.groupby('law').id.nunique())
idx=['step','id','j']
z=x.groupby(idx).size()
both=x.set_index(idx).loc[z[z==4].index].reset_index()
def table(x,by):
 return x.groupby(by).agg(n=('j','size'),up=('up','mean'),allup=('allup','mean'),meanBack=('back_z','mean'),medBack=('back_z','median'),mag=('mag','median'),medraw=('raw','median'),gain=('gain_z','median'),z=('um_z','median'),xyz=('gmean','median'),slope=('slope_z','median'),rms=('rms','median'))
if len(both):
 r=table(both,['step','law','model','j'])
 r.to_csv(d/'train_paired.csv')
 print('3, own')
 print(table(both[(both.j==3)&(both.law==both.model)],['step','law']).round(3).to_string())
 print('>=200k')
 print(table(both[(both.step>=200000)&(both.j<=5)],['j','law','model']).round(3).to_string())
 print('500k by family')
 m=table(both[(both.step==500000)&(both.j==3)&(both.model==both.law)],['source','law']);m.to_csv(d/'family.csv')
 print(m[['n','up','meanBack','z']].round(3).to_string())
else:print(table(x[(x.j==3)],['step','model']).round(3).to_string())
