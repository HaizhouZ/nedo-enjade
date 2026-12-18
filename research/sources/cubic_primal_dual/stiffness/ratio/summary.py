from fit import read
from pathlib import Path
import numpy as np,csv
frames=np.arange(615,1201,20)
steps=[0,1,5,15]
def single(tag):
 a=read(tag)
 a=a[(a['frame']%20==15)&np.isin(a['j'],steps)]
 assert np.array_equal(a['frame'].reshape(30,4,5)[:,0,0],frames)
 assert len(a)==600
 return np.stack([a[f].reshape(30,4,5) for f in ['rms_N','chiN','chiT','chi']])
cases={name:[name] for name in ['fb','soft','matched','pick']}
for tag in ['w96d1','hard_w96d1_swap','w96d1_swap','hard_w96d1']:
 cases[tag]=[tag]+[tag+'_r'+str(i) for i in range(1,5)]
for fact in ['0.0','0.25','4.0']:
 cases['b'+fact]=[f'hard_w96d1_r{i}_b{fact}' for i in range(1,5)]
res={}
with open('summary.csv','w') as f,open('modes.csv','w') as g:
 w=csv.writer(f);w.writerow('group repeats r0_mN r1_mN r5_mN r15_mN p90_15_mN q_5_15 r15_min_median r15_max_median'.split())
 u=csv.writer(g);u.writerow('group j mode normal tangential total'.split())
 for name,names in cases.items():
  a=np.stack([single(t) for t in names])
  b=np.median(a,axis=0)
  r=res[name]=b[0,:,:,0]*1000
  q=(r[:,-1]/r[:,2])**.1
  assert np.isfinite(a).all()
  end=np.median(a[:,0,:,-1,0],axis=1)*1e3
  v=np.array([*np.median(r,axis=0),np.quantile(r[:,-1],.9),np.median(q),end.min(),end.max()])
  w.writerow([name,len(names),*v]);print(name,v.round(4))
  for j,B in zip(steps,np.median(b[1:],axis=1).transpose(1,2,0)):
   for mode,val in zip(['z','x','spin','layerZ','layerX'],B):u.writerow([name,j,mode,*val])
with open('paired.csv','w') as f:
 w=csv.writer(f);w.writerow('tag baseline j n_lower median_pct p10_pct p90_pct'.split())
 for tag,base in [('pick','fb'),('matched','fb'),('hard_w96d1','w96d1_swap'),('hard_w96d1_swap','w96d1'),('hard_w96d1','hard_w96d1_swap'),('w96d1_swap','w96d1'),('b0.0','hard_w96d1'),('b0.25','hard_w96d1'),('b4.0','hard_w96d1')]:
  for j,x in zip(steps,(100*(res[tag]/res[base]-1)).T):
   w.writerow([tag,base,j,(x<0).sum(),np.median(x),*np.quantile(x,[.1,.9])])
with open('barrier.csv','w') as f:
 w=csv.writer(f);w.writerow('strength j n_frames n_body n_cloth fraction_z_median fraction_layerZ_median delta_mN_median check_uN_max'.split())
 for fact in ['0.0','0.25','1','4.0']:
  b=read('hard_w96d1_r1'+('' if fact=='1' else '_b'+fact)+'_barrier')
  for j in range(16):
   a=b[b['j']==j]
   w.writerow([fact,j,((a['below_b']+a['below_l'])>0).sum(),int(a['below_b'].sum()),int(a['below_l'].sum()),np.median(a['z']),np.median(a['layerZ']),np.median(a['delta'])*1e3,a['check'].max()*1e6])
