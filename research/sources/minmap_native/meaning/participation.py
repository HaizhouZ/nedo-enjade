import numpy as np,pandas as pd,sys
from analyze import fit,root
data=[]
for tag in sys.argv[1:]:
 p=np.load(root/f'probe_{tag}.npz')
 q=pd.DataFrame(p['features'].astype(float),columns=p['labels'])
 j=np.tile(np.arange(1,16),60)
 m=j>1
 v=np.load(root/f'fractions_{tag}.npy')
 latent=p['latent'][m].astype(float)
 y=np.stack([q.g_l1l2**2,v[:,6],v[:,7],v[:,8],v[:,0],q.p_rms,q.d_z_rms,np.log(p['meta'][:,0]),np.log(p['meta'][:,0]*0+1)+p['meta'][:,3]],1)[m]
 z=p['pred'][m,:1].astype(float)
 r=fit(latent,y,j[m])
 for i,k in enumerate(['gradient_participation','positive_g_dx_share','mean_local_cos_g_dx','global_cos_g_dx','same_direction_g_prev_share','residual_ratio','normalized_d_z_rms','abs_log_rms','abs_log_scale']):
  gain=fit(y[:,i:i+1],z,j[m])[0]
  data.append([tag,k,r[i],gain])
a=pd.DataFrame(data,columns='model quantity decoded_R2 scalar_explains_R2'.split())
print(a.pivot(columns='model',index='quantity').round(3))
a.to_csv(root/'participation.csv',index=False)
