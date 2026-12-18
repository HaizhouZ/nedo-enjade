from pathlib import Path
import numpy as np,pandas as pd
import os,sys
os.chdir(Path(__file__).resolve().parent)
p=sys.argv[1] if len(sys.argv)>1 else ''
x=pd.read_csv(p+'laws.csv')
assert len(x)==1800 and x.start_diff.max()==0 and np.isfinite(x.values).all()
print('max rel errors',x.F_check.max(),x.K_check.max(),'inside', (x.inside/x['count']).median())
v=x.pivot(index=['frame','step'],columns='seq',values='applied')
print('first diff',(v.xs(1,level='step').sub(v.xs(1,level='step')[0],axis=0)).abs().max().max())
r=[]
for i,s in v.groupby(level='step'):
 base=(s[0]+s[9])*.5
 print('step',i,'control',base.median(),'repeat abs %',100*((s[0]-s[9])/base).abs().median())
 for k in range(1,5):
  a,b=s[2*k-1],s[2*k]
  mid=(a+b)*.5
  rel=(mid/base-1)*100
  r.append(dict(step=i,m=2**(k-1),base=base.median(),low=a.median(),high=b.median(),mid=mid.median(),rel=rel.median(),worse=(rel>0).sum(),negative=((a/base-1)*100).median(),positive=((b/base-1)*100).median(),p10=rel.quantile(.1),p90=rel.quantile(.9)))
z=pd.DataFrame(r);z.to_csv(p+'report.csv',index=False)
print(z[z.step.isin([2,4,8,16])].round(3).to_string(index=False))
