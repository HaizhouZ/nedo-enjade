import pandas as pd,numpy as np
out=[]
for name in 'NM':
 q=pd.read_csv('persist_'+name+'.csv')
 for j in [5,10,15]:
  a=q[q.j==j].pivot(index='frame',columns=['pulse','factor'],values='R')
  a=a.dropna()
  b=(a[0,1.0]+a[0,1.00000001])/2
  for k in a:
   r=a[k];out.append([name,j,*k,len(b),sum(r<b),np.median(b),np.median(r),np.quantile(r,.9),r.max(),100*np.median(r/b-1),sum(r>100)])
df=pd.DataFrame(out,columns='name j at factor n better baseline R P90 Max med_pct above100'.split())
df.to_csv('persist_stats.csv',index=False)
print(df[df.j==15].round(2).to_string(index=False))
