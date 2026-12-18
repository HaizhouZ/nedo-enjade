from pathlib import Path
import numpy as np, pandas as pd
p=Path(__file__).resolve().parent
def trace(path,col='rms_N'):
 d=pd.read_csv(path)
 a=d.pivot(index='frame',columns='outer',values=col).loc[range(615,1200,20),:50]*1000
 assert a.shape==(30,51) and (a.values>0).all() and np.isfinite(a.values).all()
 return a
z={key:trace(p/f'eval/official{key}_50.csv') for key in ('05','08')}
z['FB']=trace(p.parent/'cubic_primal_dual/stiffness/ratio/rate/fb.csv')
for key,suf in [('AL+FB',''),('AL+emb','_embedded'),('high+FB','_high'),('high+emb','_embedded_high'),('FB+emb','_control_fb')]:
 z[key]=trace(p.parent/('cubic_al'+suf)/'eval/extended_500000.csv','applied_rms_N')
 assert (z[key][0]-z['FB'][0]).abs().max()<.001
a={};rows=[]
for key,t in z.items():
 d={'name':key,**{f'R{i}':t[i].median() for i in [0,5,10,15,20,30,40,50]}}
 for l,h in [(5,15),(15,30),(30,50),(15,50)]:
  v=100*(1-(t[h]/t[l])**(1/(h-l)))
  a[key,l,h]=v
  d[f'{l}-{h}']=v.median()
 d['gain15_50']=(t[15]/t[50]).median()
 d['p10'],d['p90']=v.quantile([.1,.9]);d['vsFB']=(v>a['FB',15,50]).sum() if 'FB' in z and ('FB',15,50) in a else None
 rows.append(d)
for row in rows:
 row['vsFB']=int((a[row['name'],15,50]>a['FB',15,50]).sum())
 row['remaining_pct']=100/row['gain15_50']
d=pd.DataFrame(rows);d.to_csv(p/'eval/compare50.csv',index=False)
print(d.round(3).to_string(index=False))
for k in list(z)[3:]:
 print(k,'faster than 05/08/FB',[(a[k,15,50]>a[b,15,50]).sum() for b in ['05','08','FB']], 'lower50',[(z[k][50]<z[b][50]).sum() for b in ['05','08','FB']])
print('official initial diff',abs(z['05'][0]-z['08'][0]).max())
pd.concat(z,names=['model','frame']).to_csv(p/'eval/traces50.csv')
