import pandas as pd,numpy as np
rows=[]
for name in ['fb','cubic','sphere','cloth']:
 def read(key):
  df=pd.read_csv(f'{name}_{key}.csv')
  return df[(df.frame%20)==15].copy()
 s=read('same').set_index('frame')
 t=read('trace')
 z=read('contact')
 assert len(s)==30 and s.err.max()<1e-7
 if name=='fb':ref=s
 else:np.testing.assert_allclose(s.dx,ref.dx,atol=1e-8)
 xx=s[['dx','dg','dc','cos','dbulk']].copy()
 for g in [0,1]:
  for j in [0,15]:
   part=z[(z.sphere==g)&(z.j==j)].set_index('frame')
   xx[f'k{g}_{j}']=part.k50
   xx[f'p{g}_{j}']=part.k90
 for j in [0,1,5,15]:
  part=t[t.j==j].set_index('frame')
  xx[f'r{j}']=part.rms
  if j:xx[f'slope{j}']=part.dg/part.dx
 xx['r15_5']=xx.r15/xx.r5
 xx['name']=name
 rows.append(xx)
 print(name,'valid',len(xx.r15.dropna()), 'dg lower than fb',(s.dg<ref.dg).sum())
z=pd.concat(rows);z.to_csv('frames.csv')
r=z.groupby('name',sort=False).median().T
print(r.round(6).to_string())
r.to_csv('summary.csv')
