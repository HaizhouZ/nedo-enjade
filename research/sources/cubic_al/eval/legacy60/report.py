import pandas as pd, numpy as np, json
from pathlib import Path
d=Path(__file__).resolve().parent
p=d.parents[2]
old=p/'legacy_fb_review/pcg'
new=p/'cubic_al_control_fb/eval'
prev=p/'cubic_pd_fb_embedded/eval'
def read(f,col='applied_rms_N',end=15):
 x=pd.read_csv(f).pivot(index='frame',columns='outer',values=col).loc[range(605,1200,10),:end]*1e3
 assert x.shape==(60,end+1) and np.isfinite(x.values).all()
 return x
rows=[];pairs=[]
def tab(g,name,a,b):
 np.testing.assert_allclose(a[0],b[0],atol=1.e-5) if 'force' in g else None
 for j in [i for i in [0,1,5,10,15,20,25,30,35,40,45,50] if i in a]:
  l,r=a[j],b[j]
  rec=dict(test=g,arm=name,j=j,old=l.median(),new=r.median(),p90old=l.quantile(.9),p90new=r.quantile(.9),wins=(r<l).sum(),better0=(r<b[0]).sum(),tail=(r>2*l).sum(),ratio=(r/l).median())
  for i in [5,15]:
   if j>i:
    s=l/a[i];t=r/b[i]
    rec.update({f'remainOld{i}':100*s.median(),f'remainNew{i}':100*t.median(),f'faster{i}':(t<s).sum()})
  rows.append(rec)
  for k in a.index:pairs.append([g,name,k,j,l.loc[k],r.loc[k]])
for col,method in [('applied_rms_N','force'),('rms_N','rhs')]:
 a=read(old/'native_fb500.csv',col)
 for f,name in [(prev/'cold_500000.csv','previous'),(new/'cold_500000.csv','current')]:
  tab('cold_'+method,name,a,read(f,col))
 a=read(d/'old.csv',col,50);b=read(d/'embed.csv',col,50)
 tab('rerun_'+method,'current',a,b)
 tab('rerun_'+method,'previous',a,read(d/'previous.csv',col,50))
 if method=='force':
  for mask in [a.index%20==15,a.index%20==5]:
   t=a[mask];u=b[mask]
   print('sample',t.index[0], 'R15,R50 wins:', (u[15]<t[15]).sum(),(u[50]<t[50]).sum(),'faster15-50:', (u[50]/u[15]<t[50]/t[15]).sum())
  print('outliers 15',b[15].nlargest(8).round(2).to_dict())
  print('outliers 30',b[30].nlargest(5).round(2).to_dict())
  print('5-50 faster', (b[50]/b[5]<a[50]/a[5]).sum(), '0-50 faster', (b[50]/b[0]<a[50]/a[0]).sum())
  for tag,x in [('05',read(d/'official05_50.csv','rms_N',50)),('08',read(d/'official08_50.csv','rms_N',50)),('fb',a),('embed',b)]:
   print(tag,'R15,30,50',x[[15,30,50]].median().round(3).tolist(),'pct 15-50',100*(x[50]/x[15]).median(), 'faster per round %',100*(1-(x[50]/x[15])**(1/35)).median())
tab('continuous_rhs','current',read(p/'cubic_primal_dual/eval/warm_old.csv','rms_N'),read(new/'warm_500000.csv','rms_N'))
r=pd.DataFrame(rows);r.to_csv(d/'summary.csv',index=False)
pd.DataFrame(pairs,columns=['test','arm','frame','outer','old_mN','embed_mN']).to_csv(d/'pairs.csv',index=False)
print(r.query("j==15 or (test=='rerun_force' and j in [5,20,30,40,50])").round(2).to_string(index=False))
vto=[]
for key in ['fb500','embed500']:
 x=np.array([json.loads(((p/'vto_fixed' if key=='fb500' else d)/f'{r}-{key}.json').read_text())['curves'] for r in range(5)],float)[:,:,:51]*1000
 for i,fr in enumerate([118,47,190]):
  vto.append(dict(key=key,frame=fr,**{f'R{j}':np.nanmedian(x[:,i,j]) for j in [0,5,15,30,50]}))
pd.DataFrame(vto).to_csv(d/'vto_summary.csv',index=False)
