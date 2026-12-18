from pathlib import Path
import numpy as np,pandas as pd
p=Path(__file__).resolve().parent
out=[]
for path in ['reference_F500.npz','pair_F500.npz']:
 a=np.load(p/path)
 n=len(a['nets'])
 for u,key in enumerate(a['modes'][::2]):
  for i,tag in enumerate(a['nets']):
   if tag not in ['F500','C500','M500','N500']:continue
   x=(a['matrix'][:,2*u,i]-a['matrix'][:,2*u+1,i]).reshape(60,15)[:,1:]
   y=100*np.expm1(x)
   out.append([tag,key[:-1],(x<0).sum(),(np.median(x,1)<0).sum(),*np.percentile(y,[10,50,90])])
v=pd.DataFrame(out,columns='model mode smaller frame_smaller p10 median p90'.split()).drop_duplicates(['model','mode'],keep='last')
v.to_csv(p/'scale_interventions.csv',index=False)
print(v[v['mode'].isin(['all','neutral'])].round(4).to_string(index=False))
