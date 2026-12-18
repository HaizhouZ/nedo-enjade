from pathlib import Path
import pandas as pd, numpy as np
import os
os.chdir(Path(__file__).resolve().parent)
ref=Path('../../contact3/official_spin_audit/balance')
frames=np.arange(605,1201,10)
rows=[]; raw=[]; matched=[]
def curve(f,v='rms_N'):
 x=f.pivot(index='frame',columns='outer',values=v)
 assert np.array_equal(x.index,frames) and (x>0).all().all()
 return x
def save(mode,physics,method,x,field='rhs'):
 for k,r in x.iterrows():
  raw.append(dict(mode=mode,physics=physics,method=method,frame=k,measure=field,**{f'r{j}_N':q for j,q in r.items()}))
 row=dict(mode=mode,physics=physics,method=method,measure=field)
 for j in [0,1,5,15]:
  if j in x: row[f'r{j}_mN']=x[j].median()*1e3
 for j,l in [(0,15),(1,5),(1,15),(5,15)]:
  if j in x:row[f'remaining_{j}_{l}_pct']=(x[l]/x[j]).median()*100
 rows.append(row)
def pair(mode,physics,method,model,p,y,field='rhs'):
 a=y[15]/p[15]
 matched.append(dict(mode=mode,physics=physics,pcg=method,network=model,measure=field,pcg_wins=int((a>1).sum()),ratio10=a.quantile(.1),ratio50=a.median(),ratio90=a.quantile(.9)))
base=pd.read_csv(ref/'control.csv',dtype={'model':str})
nets={}
for model in ['05','08']:
 y=curve(base.query("variant=='shared_cold_exact' and model==@model"))
 save('cold','cubic',model,y);nets[model]=y
for budget in ['8','100']:
 for variant in ['','_nocap']:
  name='pcg'+budget+('_cap' if not variant else '')
  data=pd.read_csv(f'cubic_{budget}{variant}.csv')
  assert len(data)==960 and data.ok.all()
  p=curve(data)
  np.testing.assert_allclose(p[0],nets['05'][0],rtol=5e-6)
  save('cold','cubic',name,p)
  for model,y in nets.items():pair('cold','cubic',name,model,p,y)
for field,column in [('rhs','rms_N'),('dual','applied_rms_N')]:
 y=curve(pd.read_csv('native_fb500.csv'),column);save('cold','FB','FB500',y,field)
 for budget in ['8','100']:
  p=curve(pd.read_csv(f'native_{budget}.csv'),column)
  np.testing.assert_allclose(p[0],y[0],rtol=5e-6)
  save('cold','FB','pcg'+budget,p,field)
  pair('cold','FB','pcg'+budget,'FB500',p,y,field)
for model in ['05','08']:
 data=pd.read_csv(f'warm_cubic_{model}.csv',dtype={'model':str})
 assert pd.read_csv(f'warm_linear_{model}.csv').ok.all()
 y=curve(data[data.model==model]);p=curve(data[data.model=='pcg'])
 save('warm'+model,'cubic',model,y);save('warm'+model,'cubic','pcg100',p)
 pair('warm'+model,'cubic','pcg100',model,p,y)
data=pd.read_csv('warm_native.csv').rename(columns={'iter':'outer'})
p=curve(data[data.method=='pcg'],'rms')*np.sqrt(3);y=curve(data[data.method=='fb'],'rms')*np.sqrt(3)
np.testing.assert_allclose(y[0],p[0],rtol=1e-5)
save('warm','FB','FB500',y);save('warm','FB','pcg100',p)
pair('warm','FB','pcg100','FB500',p,y)
pd.DataFrame(raw).to_csv('frames.csv',index=False)
pd.DataFrame(matched).to_csv('paired.csv',index=False)
pd.DataFrame(rows).to_csv('summary.csv',index=False)
print(pd.DataFrame(rows).round(3).to_string(index=False))
print(pd.DataFrame(matched).round(2).to_string(index=False))
