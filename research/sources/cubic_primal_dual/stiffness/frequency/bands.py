from scipy.fft import dctn
import pandas as pd,numpy as np
li=[]
for m in ('fb','matched','soft'):
 r=pd.read_csv(m+'_extra.csv')
 x=np.load(m+'_extra.npy').reshape(-1,5,51,51,3).astype(float)
 u=dctn(x,axes=(2,3),norm='ortho')
 p=(u**2).sum(axis=(1,4))
 f=np.hypot(*np.indices((51,51)))
 total=p.sum((1,2))
 np.testing.assert_allclose(np.sqrt(total/13005),r.gain,atol=1e-6)
 r['law']=m
 for name,b in [('translation',f==0),('long',f<8),('medium',(f>=8)&(f<32)),('short',f>=32)]:
  r[name]=p[:,b].sum(axis=1)/np.maximum(total,1e-25)
 r['lateral']=(x[...,:2]**2).sum((1,2,3,4))/np.maximum(total,1e-25)
 r['off']=np.sqrt(np.maximum(0,r.gain**2-r.projection**2))
 li.append(r)
s=pd.concat(li)
s.to_csv('transfer_all.csv',index=False)
g=s.groupby(['law','mode','amp','j']).median()
g.to_csv('transfer_summary.csv')
print(g.query('j==5 and mode in ["layer4","rotation","noise"]').round(3).to_string())
