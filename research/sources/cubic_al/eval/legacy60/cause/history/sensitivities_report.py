import numpy as np,pandas as pd
from pathlib import Path
r=pd.read_csv('sphere_effect.csv')
bad=np.isin(r.frame,[745,805,825,845,855,1075,1095,1195])
f=np.ones(60)/60
h=bad.astype(float)/8
e=(1-bad.astype(float))/52
l=h-e
q=[]
for fn in sorted(Path('.').glob('sensitivity_*.npz')):
 d=np.load(fn)
 for k in ['scale','trunk','head','amplitude','direction']:
  G=d['kernel_'+k]
  mag=np.sqrt(G.diagonal())
  cos=G/np.outer(mag,mag)
  q.append([fn.stem[12:],k,np.median(cos[bad][:,~bad]),np.min(cos[bad][:,~bad]),h@G@e/np.sqrt((h@G@h)*(e@G@e)),np.sqrt((l@G@l)/(f@G@f)),np.linalg.eigvalsh(G)[-1]/G.trace(),np.sqrt((l@G@l-(l@G@f)**2/(f@G@f))/(f@G@f))])
a=pd.DataFrame(q,columns='ck kind median min means contrast first ortho'.split())
a.to_csv('sensitivity.csv',index=False)
print(a.round(5).to_string(index=False))
d=np.load('sensitivity_F500000.npz')
cmp=pd.read_csv('controlled_effect.csv')
y=[]
for k in ['scale','trunk','head','amplitude','direction']:
 z=d['effect_'+k]*1e6
 if k=='scale':print('verify',np.max(abs(z[:,0]-cmp.fb.values.reshape(66,60)*1e6)))
 for name,v in [('current',z[:,0]-z[:,4]),('scale',z[:,0]-z[:,3]),('swapZ',z[:,1]-z[:,0]),('swap',z[:,2]-z[:,0])]:
  p=v@h;b=v@e
  y.append([k,name,p.mean(),b.mean(),sum(p*b>0),np.corrcoef(p,b)[0,1],np.sqrt(np.mean((p-b)**2)/np.mean((v@f)**2))])
b=pd.DataFrame(y,columns='kind source hard easy same corr ratio'.split())
b.to_csv('update_transfer.csv',index=False)
print(b.round(5).to_string(index=False))
