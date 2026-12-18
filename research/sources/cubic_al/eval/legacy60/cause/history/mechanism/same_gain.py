import pandas as pd,numpy as np
from scipy.stats import rankdata
q=[]
for law in 'FC':
 for d in 'FC':
  x=np.load(f'ctrl_{law}_{d}.npy')[:,:,:,2]
  for j in [2,3,4,5,10,15]:
   v=x[:,j-1]
   m=np.isin(np.arange(605,1201,10),[745,805,825,845,855,1075,1095,1195])
   diff=v[:,3]-v[:,0]
   def auc(a):return (rankdata(a)[m].sum()-36)/(8*52)
   q.append([law,d,j,*np.median(np.exp(v[m]),axis=0),np.median(np.exp(diff[m])),np.median(np.exp(diff[~m])),np.sum(diff>0),auc(diff),np.percentile(diff,90)-np.percentile(diff,10)])
r=pd.DataFrame(q,columns='law dir j FF FC CF CC ratio_hard ratio_rest positive auc spread'.split())
print(r.round(3).to_string(index=False))
r.to_csv('same_gain.csv',index=False)
