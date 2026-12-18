import numpy as np,pandas as pd
from scipy.fft import dctn
rows=[]
for m in ['fb','soft','matched']:
 a=np.load(m+'_raw.npy',mmap_mode='r')
 for i in range(30):
  r=a[i,5:,1].reshape(11,5,51,51,3).astype('d')
  spec=dctn(r,axes=(2,3),norm='ortho')
  freq=np.hypot(*np.indices((51,51)))
  for name,mask in [('all',freq>=0),('long',freq<8),('medium',(freq>=8)&(freq<32)),('short',freq>=32)]:
   u=spec[:,:,mask,:].reshape(11,-1)
   length=np.linalg.norm(u,axis=1)
   v=u/length[:,None]
   cos=(v[1:]*v[:-1]).sum(1)
   c2=(v[2:]*v[:-2]).sum(1)
   rows.append((m,615+20*i,name,np.median(cos),np.median(c2),length[-1]/length[0],np.mean(cos<0),np.sum(np.mean(v*(-1.)**np.arange(11)[:,None],0)**2)))
s=pd.DataFrame(rows,columns='law frame band cosine_lag1 cosine_lag2 remaining5 signflip alternating'.split())
s.to_csv('time.csv',index=False)
print(s.groupby(['law','band']).median().round(3).to_string())
