import numpy as np,pandas as pd
def stats(x):
 z=x[:,2];w=x[:,5];p=x[:,6]
 y=x[:,3:6].sum(1);g=x[:,:3].sum(1)
 return dict(n=len(x),shrink=sum(w>0),pre_minus=sum((z<0)&(w>0)),pre_plus=sum((z>=0)&(w>0)),frozen_minus=sum((p<0)&(w>0)),both=sum((p<0)&(w>0)&(z<0)),by50=sum((p<0)&(w>0)&(x[:,7]>0)),by80=sum((p<0)&(w>0)&(x[:,8]>0)),xyz_shrink=sum(y>0),xyz_cross=sum((g<0)&(y>0)),increasing=sum((np.diff(x[:,6:10],axis=1)>=0).all(1)),restorerr=x[:,10].max(),mismatch=sum((x[:,9]>0)!=(w>0)))
allrows={}
for law in 'FC':
 for net in 'FC':
  x=np.load('over_'+net+net+net+'_'+law+'.npy').reshape(-1,11)
  assert np.isfinite(x).all()
  allrows[law+net]=x
for k,f in [('F',np.vstack([allrows['FF'],allrows['FC']])),('C',np.vstack([allrows['CF'],allrows['CC']]))]:
 allrows[k]=f
for k in ['F','C']:
 a=allrows[k];b=allrows['C' if k=='F' else 'F']
 ix=(a[:,5]>0)&(b[:,5]<0)
 allrows[k+'only']=a[ix]
s=pd.DataFrame({k:stats(x) for k,x in allrows.items()}).T;print(s.to_string());s.to_csv('over_summary.csv')
