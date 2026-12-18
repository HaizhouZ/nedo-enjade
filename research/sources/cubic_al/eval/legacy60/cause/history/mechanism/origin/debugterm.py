from pathlib import Path
import torch,numpy as np
d=Path(__file__).resolve().parent
for arm in ['FFF','CCC']:
 a,b=[torch.load(d/f'terms_{arm}_{k}.pt',map_location='cpu',weights_only=True).numpy() for k in 'FC']
 e=(a-b)*np.array([1,1,-1])[None,None,:,None]
 err=np.linalg.norm(e.sum(2),axis=-1)
 print(arm,np.quantile(err,[.25,.5,.75,.9,.95,.99,1]),(err>1e-8).sum())
 ind=np.unravel_index(err.argmax(),err.shape)
 print(ind,a[ind],b[ind])
