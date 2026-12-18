from analyze import fit,root
import sys,numpy as np,pandas as pd
rows=[]
for tag in sys.argv[1:]:
 t=np.load(root/f'probe_{tag}.npz')
 j=np.tile(np.arange(1,16),60)
 a=j>1
 h=t['latent'][a].astype(float)
 f=np.load(root/f'fractions_{tag}.npy')[a].astype(float)
 s=t['pred'][a,0].astype(float)
 names='p_fraction p_local p_global v_fraction v_local v_global dx_fraction dx_local dx_global z_fraction active relative_size'.split()
 r2=fit(h,f,j[a])
 for name,y,u in zip(names,f.T,r2):
  coef=fit(y[:,None],s[:,None],j[a])[0]
  rows.append([tag,name,u,coef])
r=pd.DataFrame(rows,columns='name feature decoded_R2 log_gain_R2'.split())
print(r.pivot(index='feature',columns='name',values=['decoded_R2','log_gain_R2']).round(3).to_string())
r.to_csv(root/'fractions.csv',index=False)
